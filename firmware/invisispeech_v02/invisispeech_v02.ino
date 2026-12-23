// InvisiSpeech firmware v0.2 for the Seeed XIAO nRF52840 Sense (bench-top).
//
// Streams the PDM sensor over BLE as framed 4-bit IMA ADPCM at 8 kHz.
// Written from scratch as new files; the original sketch in firmware/ is left
// untouched because the repository licence (CC BY-NC-ND 4.0) does not allow
// distributing modified copies of it.
//
// Changes from v0.1 (see README.md in this folder for details):
//   1. Packet framing: every notification has a 14-byte header with a sequence
//      number, sample index and ADPCM state, so the laptop detects loss and
//      resyncs on the next packet. Format: protocol/PACKET_FORMAT_v2.md
//   2. ADPCM predictor clamped in 32 bits (no int16 wrap on loud input).
//   3. PDM interrupt writes into a queue of blocks instead of one shared buffer.
//   4. 63-tap anti-alias FIR before 16 -> 8 kHz decimation.
//   5. BLE pairing and encryption (LE Secure Connections, passkey by default).
//   Also: payload sized to the negotiated MTU, notify() result checked, custom
//   128-bit UUIDs, IMU gestures removed (the custom PCB has no IMU), info
//   characteristic with counters for measuring loss.
//
// Board: "Seeed XIAO nRF52840 Sense" from the Seeed nRF52 core (not "mbed").

#include <bluefruit.h>
#include <PDM.h>

#include "block_queue.h"
#include "config.h"
#include "level_meter.h"
#include "packet.h"
#include "streamer.h"

#if SECURITY_MODE == SECURITY_OPEN
#define AUDIO_SECMODE SECMODE_OPEN
#define REQUIRED_SEC_LEVEL 1
#elif SECURITY_MODE == SECURITY_JUST_WORKS
#define AUDIO_SECMODE SECMODE_ENC_NO_MITM
#define REQUIRED_SEC_LEVEL 2
#elif SECURITY_MODE == SECURITY_LESC_PASSKEY
// LE Secure Connections with MITM only (security mode 1 level 4). Plain
// SECMODE_ENC_WITH_MITM would also accept legacy passkey pairing, whose passkey and
// keys can be recovered from a sniffed pairing exchange.
#define AUDIO_SECMODE SECMODE_ENC_WITH_LESC_MITM
#define REQUIRED_SEC_LEVEL 4
#else
#error "Unknown SECURITY_MODE"
#endif

static const uint16_t kSampleRateHz = 8000;
static const uint16_t kInfoLen = 30;

BLEService gService(UUID_SERVICE);
BLECharacteristic gAudioChr(UUID_AUDIO);
BLECharacteristic gInfoChr(UUID_INFO);

static BlockQueue gQueue;
static Streamer gStreamer;

// Set from BLE callbacks (BLE task), consumed in loop(). The laptop's wish is a
// level (gWantStream) plus a counter that goes up on every subscribe, so a quick
// unsubscribe + resubscribe (or disconnect + reconnect + subscribe) between two
// loop() passes still restarts the stream instead of being lost.
static volatile bool gWantStream = false;
static volatile uint32_t gSubscribeCount = 0;
static uint32_t gSubscribeSeen = 0;
static volatile uint16_t gConnHandle = BLE_CONN_HANDLE_INVALID;
static volatile bool gPasskeyShown = false;

static bool gStreaming = false;
static bool gStreamerStarted = false;  // false until the first block after start
static uint8_t gWarmupBlocks = 0;       // blocks still to discard after sensor power-on
static uint32_t gLastStatsMs = 0;
static uint32_t gLastInfoMs = 0;

// ------------------------------------------------------------------ LEDs ----
// XIAO LEDs are active low. Blue blinks while advertising, blue is solid when
// connected, green is solid while streaming, red is on while a pairing passkey
// is waiting to be typed on the laptop.
static void led(int pin, bool on) { digitalWrite(pin, on ? LOW : HIGH); }

static void updateLeds() {
  const bool connected = Bluefruit.connected();
  led(LED_RED, gPasskeyShown);
  led(LED_GREEN, gStreaming);
  if (gStreaming) {
    led(LED_BLUE, false);
  } else if (connected) {
    led(LED_BLUE, true);
  } else {
    led(LED_BLUE, (millis() / 250) & 1);
  }
}

// ------------------------------------------------------------------- PDM ----
// Interrupt context: copy the block into the queue and return. Always read the
// PDM buffer, even when the queue is full, or the PDM driver stops itself.
static void onPdmData() {
  int n = PDM.available() / 2;
  if (n > PDM_BLOCK_SAMPLES) n = PDM_BLOCK_SAMPLES;
  AudioBlock* slot = bq_producer_slot(&gQueue);
  if (slot) {
    PDM.read(slot->samples, n * 2);
    bq_producer_commit(&gQueue, (uint16_t)n);
  } else {
    static int16_t discard[PDM_BLOCK_SAMPLES];
    PDM.read(discard, n * 2);
    bq_producer_drop(&gQueue, (uint16_t)n);
  }
}

static bool startPdm() {
  bq_reset(&gQueue);  // PDM is stopped here, so the interrupt cannot race this
  PDM.onReceive(onPdmData);
  PDM.setBufferSize(PDM_BLOCK_SAMPLES * 2);
#if SENSOR == SENSOR_V2S200D
  PDM.setPins(SENSOR_PIN_DATA, SENSOR_PIN_CLK, SENSOR_PIN_PWR);
#endif
  gWarmupBlocks = SENSOR_WARMUP_BLOCKS;
  // 16 kHz makes the library use a 1.280 MHz clock, inside the V2S200D's 1.2 to
  // 3.3 MHz normal mode, and sample DATA on the falling edge, which is where the
  // V2S200D is valid with SELECT high.
  if (PDM.begin(1, 16000) != 1) return false;
  PDM.setGain(SENSOR_PDM_GAIN);  // after begin(), which resets it to the default
  return true;
}

// ------------------------------------------------------------- streaming ----
static bool sendPacket(void* ctx, const uint8_t* data, uint16_t len) {
  (void)ctx;
  const uint16_t conn = gConnHandle;
  if (conn == BLE_CONN_HANDLE_INVALID) return false;
  return gAudioChr.notify(conn, data, len);
}

static uint16_t currentMtu() {
  BLEConnection* c = Bluefruit.Connection(gConnHandle);
  return c ? c->getMtu() : BLE_GATT_ATT_MTU_DEFAULT;
}

static void startStreaming() {
  if (gStreaming) return;
  if (!startPdm()) {
    Serial.println("ERROR: PDM start failed");
    return;
  }
  gStreaming = true;
  gStreamerStarted = false;
  gLastStatsMs = millis();
  Serial.print("Streaming started, ATT MTU ");
  Serial.println(currentMtu());
}

static void stopStreaming() {
  if (!gStreaming) return;
  PDM.end();
  if (gStreamerStarted) streamer_flush(&gStreamer, sendPacket, nullptr);
  gStreaming = false;
  gStreamerStarted = false;
  Serial.println("Streaming stopped");
}

static void pumpAudio() {
  const AudioBlock* b;
  while ((b = bq_peek(&gQueue)) != nullptr) {
    if (gWarmupBlocks > 0) {
      gWarmupBlocks--;
      bq_pop(&gQueue);
      continue;
    }
    if (!gStreamerStarted) {
      const uint16_t payload = streamer_payload_for_mtu(currentMtu(), PREFERRED_PAYLOAD_BYTES);
      streamer_start(&gStreamer, AUDIO_GAIN, payload, b->start16);
      gStreamerStarted = true;
      if (payload < 100) {
        Serial.print("WARNING: small ATT MTU, payload only ");
        Serial.print(payload);
        Serial.println(" bytes per packet; throughput may not keep up");
      }
    } else {
      // The MTU exchange can finish after the stream starts; grow packets then.
      const uint16_t payload = streamer_payload_for_mtu(currentMtu(), PREFERRED_PAYLOAD_BYTES);
      if (payload * 2 > gStreamer.samples_per_packet) gStreamer.samples_per_packet = payload * 2;
    }
    streamer_push_block(&gStreamer, b->start16, b->samples, b->n, sendPacket, nullptr);
    bq_pop(&gQueue);
  }
}

static void put16(uint8_t* p, uint16_t v) {
  p[0] = v & 0xFF;
  p[1] = v >> 8;
}
static void put32(uint8_t* p, uint32_t v) {
  for (int i = 0; i < 4; i++) p[i] = (v >> (8 * i)) & 0xFF;
}

// Layout documented in protocol/PACKET_FORMAT_v2.md ("Info characteristic").
static void updateInfo() {
  uint8_t info[kInfoLen];
  info[0] = PKT_FORMAT_VERSION;
  info[1] = FW_VERSION_MAJOR;
  info[2] = FW_VERSION_MINOR;
  info[3] = SECURITY_MODE;
  put16(info + 4, kSampleRateHz);
  put16(info + 6, gStreamerStarted ? gStreamer.samples_per_packet : 0);
  put16(info + 8, gConnHandle != BLE_CONN_HANDLE_INVALID ? currentMtu() : 0);
  put16(info + 10, (uint16_t)(AUDIO_GAIN * 100.0f + 0.5f));
  put32(info + 12, gStreamer.stats.packets_sent);
  put32(info + 16, gStreamer.stats.packets_failed);
  put32(info + 20, gStreamer.stats.samples_missing);
  put32(info + 24, gStreamer.stats.samples_clipped);
  info[28] = SENSOR;
  info[29] = SENSOR_PDM_GAIN;
  gInfoChr.write(info, kInfoLen);
}

static void printStats() {
  Serial.print("stats sent=");
  Serial.print(gStreamer.stats.packets_sent);
  Serial.print(" failed=");
  Serial.print(gStreamer.stats.packets_failed);
  Serial.print(" missing_samples=");
  Serial.print(gStreamer.stats.samples_missing);
  Serial.print(" clipped_samples=");
  Serial.print(gStreamer.stats.samples_clipped);
  Serial.print(" pdm_dropped_blocks=");
  Serial.print(gQueue.dropped_blocks);
  Serial.print(" mtu=");
  Serial.println(currentMtu());
}

// ------------------------------------------------------------ BLE events ----
static void onConnect(uint16_t conn) {
  gConnHandle = conn;
  BLEConnection* c = Bluefruit.Connection(conn);
  c->requestMtuExchange(BLE_GATT_ATT_MTU_MAX);
  Serial.println("Connected");
}

static void onDisconnect(uint16_t conn, uint8_t reason) {
  (void)conn;
  gConnHandle = BLE_CONN_HANDLE_INVALID;
  gWantStream = false;
  gPasskeyShown = false;
  Serial.print("Disconnected, reason 0x");
  Serial.println(reason, HEX);
}

// Streaming follows the laptop's notification subscription. With security on,
// the CCCD can only be written over an encrypted, paired link.
static void onCccdWrite(uint16_t conn, BLECharacteristic* chr, uint16_t value) {
  (void)conn;
  if (chr != &gAudioChr) return;
  if (value & BLE_GATT_HVX_NOTIFICATION) {
    gSubscribeCount = gSubscribeCount + 1;
    gWantStream = true;
  } else {
    gWantStream = false;
  }
}

#if SECURITY_MODE == SECURITY_LESC_PASSKEY
static bool onPasskey(uint16_t conn, uint8_t const passkey[6], bool match_request) {
  (void)conn;
  (void)match_request;
  Serial.print("PAIRING PASSKEY: ");
  for (int i = 0; i < 6; i++) Serial.write(passkey[i]);
  Serial.println("  <- type this on the laptop");
  gPasskeyShown = true;
  return true;
}
#endif

static void onPairComplete(uint16_t conn, uint8_t status) {
  (void)conn;
  gPasskeyShown = false;
  if (status == BLE_GAP_SEC_STATUS_SUCCESS)
    Serial.println("Pairing succeeded, bond stored");
  else {
    Serial.print("Pairing failed, status 0x");
    Serial.println(status, HEX);
  }
}

// Security level of the link: 1 open, 2 encrypted (Just Works), 3 encrypted with
// MITM (legacy passkey), 4 LE Secure Connections with MITM.
static uint8_t linkSecurityLevel(BLEConnection* c) {
  if (!c) return 0;
  ble_gap_conn_sec_mode_t m = c->getSecureMode();
  return m.sm == 1 ? m.lv : 0;
}

static void onSecured(uint16_t conn) {
  BLEConnection* c = Bluefruit.Connection(conn);
  Serial.print("Link encrypted, security level ");
  Serial.print(linkSecurityLevel(c));
  Serial.print(linkSecurityLevel(c) >= 4 ? " (LE Secure Connections)" : " (legacy or no MITM)");
  Serial.print(", bonded=");
  Serial.println(c && c->bonded() ? "yes" : "no");
}

static void startAdvertising() {
  Bluefruit.Advertising.addFlags(BLE_GAP_ADV_FLAGS_LE_ONLY_GENERAL_DISC_MODE);
  Bluefruit.Advertising.addTxPower();
  Bluefruit.Advertising.addService(gService);  // 128-bit UUID fills most of the packet
  Bluefruit.ScanResponse.addName();
  Bluefruit.Advertising.restartOnDisconnect(true);
  Bluefruit.Advertising.setInterval(32, 244);  // units of 0.625 ms
  Bluefruit.Advertising.setFastTimeout(30);
  Bluefruit.Advertising.start(0);
}

// ---------------------------------------------------------- wiring test ----
// Reads the sensor for about half a second and prints its raw level. Needs no
// laptop software or pairing, only the serial monitor.
static void wiringTest() {
  if (gStreaming) {
    Serial.println("Stop streaming first");
    return;
  }
  if (!startPdm()) {
    Serial.println("ERROR: PDM start failed");
    return;
  }
  LevelMeter m;
  level_reset(&m);
  const uint32_t t0 = millis();
  while (millis() - t0 < 600) {
    const AudioBlock* b = bq_peek(&gQueue);
    if (!b) {
      delay(1);
      continue;
    }
    if (gWarmupBlocks > 0)
      gWarmupBlocks--;
    else
      level_push(&m, b->samples, b->n);
    bq_pop(&gQueue);
  }
  PDM.end();
  Serial.print("wiring test: samples=");
  Serial.print(m.n);
  if (m.n) {
    Serial.print(" min=");
    Serial.print(m.min);
    Serial.print(" max=");
    Serial.print(m.max);
    Serial.print(" mean=");
    Serial.print(level_mean(&m), 1);
    Serial.print(" rms=");
    Serial.print(level_ac_rms(&m), 1);
  }
  Serial.println();
  switch (level_verdict(&m)) {
    case LEVEL_NO_DATA: Serial.println("NO DATA: PDM did not run"); break;
    case LEVEL_FLAT: Serial.println("FLAT: check power, CLK, DATA and which way the flex is inserted"); break;
    case LEVEL_CLIPPING: Serial.println("CLIPPING: signal present but too loud, or a loose wire"); break;
    case LEVEL_ALIVE: Serial.println("ALIVE: tap the sensor and run again, rms should rise"); break;
  }
}

// ---------------------------------------------------------- serial menu ----
static void handleSerial() {
  while (Serial.available()) {
    const int ch = Serial.read();
    if (ch == 's') {
      printStats();
    } else if (ch == 'w') {
      wiringTest();
    } else if (ch == 'c') {
      Bluefruit.Periph.clearBonds();
      Serial.println("All bonds cleared. Remove the device from the laptop's Bluetooth list too.");
    } else if (ch == 'h' || ch == '?') {
      Serial.println("s = stats, w = wiring test, c = clear bonds, h = help");
    }
  }
}

// ----------------------------------------------------------------- setup ----
void setup() {
  Serial.begin(115200);
  pinMode(LED_RED, OUTPUT);
  pinMode(LED_GREEN, OUTPUT);
  pinMode(LED_BLUE, OUTPUT);
  led(LED_RED, false);
  led(LED_GREEN, false);
  led(LED_BLUE, false);

  // Seeed: do not hold P0.14 high while a battery charges, or P0.31 can reach its
  // 3.6 V limit. The core sets it high at boot. Low costs about 3 uA of battery.
  pinMode(VBAT_ENABLE, OUTPUT);
  digitalWrite(VBAT_ENABLE, LOW);

#if SENSOR == SENSOR_V2S200D
  // Keep the onboard air microphone unpowered.
  pinMode(PIN_PDM_PWR, OUTPUT);
  digitalWrite(PIN_PDM_PWR, LOW);
#endif

  Bluefruit.autoConnLed(false);
  Bluefruit.configPrphBandwidth(BANDWIDTH_MAX);  // ATT MTU up to 247, larger event length
  Bluefruit.begin();
  Bluefruit.setTxPower(4);
  Bluefruit.setName(DEVICE_NAME);
  Bluefruit.Periph.setConnectCallback(onConnect);
  Bluefruit.Periph.setDisconnectCallback(onDisconnect);
  Bluefruit.Periph.setConnInterval(6, 12);  // 7.5-15 ms

#if SECURITY_MODE == SECURITY_LESC_PASSKEY
  // Display-only IO: the laptop types the passkey we print (LESC passkey entry).
  Bluefruit.Security.setIOCaps(true, false, false);
  Bluefruit.Security.setPairPasskeyCallback(onPasskey);
#endif
  Bluefruit.Security.setPairCompleteCallback(onPairComplete);
  Bluefruit.Security.setSecuredCallback(onSecured);

  gService.begin();

  gAudioChr.setProperties(CHR_PROPS_NOTIFY);
  gAudioChr.setPermission(AUDIO_SECMODE, SECMODE_NO_ACCESS);
  gAudioChr.setMaxLen(PKT_HEADER_BYTES + PKT_MAX_PAYLOAD_BYTES);
  gAudioChr.setCccdWriteCallback(onCccdWrite);
  gAudioChr.begin();

  gInfoChr.setProperties(CHR_PROPS_READ);
  gInfoChr.setPermission(AUDIO_SECMODE, SECMODE_NO_ACCESS);
  gInfoChr.setFixedLen(kInfoLen);
  gInfoChr.begin();
  updateInfo();

  startAdvertising();

  Serial.println("InvisiSpeech firmware v0.2");
#if SENSOR == SENSOR_V2S200D
  Serial.println("Sensor: external V2S200D (PWR D3, CLK D4, DATA D5)");
#else
  Serial.println("Sensor: onboard microphone");
#endif
#if SECURITY_MODE == SECURITY_OPEN
  Serial.println("WARNING: SECURITY_OPEN, audio is unencrypted. Debug only.");
#endif
  Serial.println("Advertising as " DEVICE_NAME ". Serial: s = stats, w = wiring test, c = clear bonds");
}

// ------------------------------------------------------------------ loop ----
void loop() {
  // Follow the laptop's subscription. A new subscribe always starts a new stream.
  const bool want = gWantStream;
  const uint32_t subs = gSubscribeCount;
  if (gStreaming && (!want || subs != gSubscribeSeen)) stopStreaming();
  if (want && !gStreaming && subs != gSubscribeSeen) {
    gSubscribeSeen = subs;
    BLEConnection* c = Bluefruit.Connection(gConnHandle);
    if (!c) {
      // disconnected again before we got here
    } else if (linkSecurityLevel(c) < REQUIRED_SEC_LEVEL) {
      Serial.print("Refusing to stream: link security level ");
      Serial.print(linkSecurityLevel(c));
      Serial.print(", need ");
      Serial.println(REQUIRED_SEC_LEVEL);
    } else {
      startStreaming();
    }
  }

  if (gStreaming) pumpAudio();

  const uint32_t now = millis();
  if (now - gLastInfoMs >= 1000) {
    gLastInfoMs = now;
    updateInfo();
  }
#if SERIAL_STATS_INTERVAL_MS > 0
  if (gStreaming && now - gLastStatsMs >= SERIAL_STATS_INTERVAL_MS) {
    gLastStatsMs = now;
    printStats();
  }
#endif
  handleSerial();
  updateLeds();

  // Nothing queued: sleep until the next PDM block (one every 16 ms).
  if (!gStreaming || bq_peek(&gQueue) == nullptr) delay(1);
}
