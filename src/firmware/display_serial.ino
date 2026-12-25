/*
  Atölye CV Takip: seri porttan beslenen küçük ekran, LED ve buzzer.

  Bilgisayar her satırda bir JSON gönderir (115200 baud, UTF-8), bkz. src/hardware_bridge.py:
    {"out":2,"last":"DeWalt Matkap","event":"ALINDI"}
  "event" yalnızca bir şey olduğunda doludur. Boş gelen satırlar durumu tekrarlar ve ses çalmaz.

  Kart     : ESP32 veya Arduino Uno / Nano
  Kitaplık : U8g2 (olikraus) ve ArduinoJson 7 (bblanchon), Arduino IDE > Library Manager
  Ekran    : 0,96" SSD1306 128x64 I2C (3,3 V). VCC, GND, SDA, SCL.
             ESP32: SDA 21, SCL 22. Uno / Nano: SDA A4, SCL A5.
  LED      : LED_PIN ile GND arasına 330 ohm dirençle. Dışarıda alet varken yanar.
  Buzzer   : pasif buzzer, BUZZER_PIN ile GND arasına.

  Arduino IDE bu dosyayı açarken "display_serial" adlı bir klasöre taşımayı önerir, kabul edin.
*/

#include <Arduino.h>
#include <ArduinoJson.h>
#include <U8g2lib.h>
#include <Wire.h>

#if defined(ESP32)
const uint8_t LED_PIN = 2;
const uint8_t BUZZER_PIN = 25;  // ESP32-S3 / C3 kartlarında 25 yoktur, boş bir pin yazın
#else
const uint8_t LED_PIN = 13;
const uint8_t BUZZER_PIN = 8;
#endif

// "_te" yazı tiplerinde ğ, ş, ı ve İ vardır, "_tf" ve "_tr" olanlarda yoktur.
#if defined(__AVR__)
#define TITLE_FONT u8g2_font_helvB08_te  // Uno'da yer dar
#else
#define TITLE_FONT u8g2_font_helvB14_te
#endif
#define TEXT_FONT u8g2_font_helvB08_te
#define NUMBER_FONT u8g2_font_helvB24_tn

// 1,3" ekranların çoğu SH1106'dır: o zaman U8G2_SH1106_128X64_NONAME_1_HW_I2C yazın.
U8G2_SSD1306_128X64_NONAME_1_HW_I2C display(U8G2_R0, U8X8_PIN_NONE);

const unsigned long SILENCE_MS = 15000;  // bilgisayar en geç 5 saniyede bir yazar
const size_t LINE_SIZE = 160;
const size_t NAME_SIZE = 64;

struct Tone {
  uint16_t frequency;
  uint16_t duration;
};
// src/sound.py ile aynı: yükselen ses alındı, alçalan ses geri kondu
const Tone TAKEN_TONES[2] = {{784, 90}, {1175, 140}};
const Tone RETURNED_TONES[2] = {{1175, 90}, {784, 140}};

char line[LINE_SIZE];
size_t lineLength = 0;
bool lineTooLong = false;

int outCount = 0;
char lastTool[NAME_SIZE] = "";
const char *lastEvent = "";
bool linked = false;
unsigned long lastLineAt = 0;

const Tone *melody = nullptr;
uint8_t melodyStep = 0;
unsigned long nextToneAt = 0;

void playTones() {
  if (melody == nullptr || (long)(millis() - nextToneAt) < 0) return;
  if (melodyStep == 2) {
    melody = nullptr;
    return;
  }
  const Tone &t = melody[melodyStep++];
  tone(BUZZER_PIN, t.frequency, t.duration);
  nextToneAt = millis() + t.duration;
}

void startTones(const Tone *tones) {
  melody = tones;
  melodyStep = 0;
  nextToneAt = millis();
}

// Adı ekrana sığan iki satıra böler, kelime ortasından bölmez.
void drawName(int y) {
  char first[NAME_SIZE];
  strcpy(first, lastTool);
  const char *second = "";
  while (display.getUTF8Width(first) > 128) {
    char *space = strrchr(first, ' ');
    if (space == nullptr) break;
    *space = '\0';
    second = lastTool + (space - first) + 1;
  }
  display.drawUTF8(0, y, first);
  display.drawUTF8(0, y + 13, second);
}

void drawScreen() {
  display.firstPage();
  do {
    if (!linked) {
      display.setFont(TITLE_FONT);
      display.drawUTF8(0, 24, "Bağlantı yok");
      display.setFont(TEXT_FONT);
      display.drawUTF8(0, 44, "Bilgisayardaki uygulama");
      display.drawUTF8(0, 57, "bekleniyor");
      continue;
    }
    if (outCount == 0) {
      display.setFont(TITLE_FONT);
      display.drawUTF8(0, 14, "Tüm aletler");
      display.drawUTF8(0, 30, "yerinde");
      display.setFont(TEXT_FONT);
    } else {
      char number[8];
      snprintf(number, sizeof(number), "%d", outCount);
      display.setFont(NUMBER_FONT);
      display.drawStr(0, 26, number);
      int x = display.getStrWidth(number) + 8;
      display.setFont(TEXT_FONT);
      display.drawUTF8(x, 12, "alet dışarıda");
      display.drawUTF8(x, 26, lastEvent);
    }
    if (lastTool[0] != '\0') {
      display.drawHLine(0, 36, 128);
      drawName(49);
    }
  } while (display.nextPage());
}

void handleLine() {
  JsonDocument message;
  if (deserializeJson(message, line) != DeserializationError::Ok || !message["out"].is<int>()) return;

  int out = message["out"];
  const char *name = message["last"] | "";
  const char *event = message["event"] | "";
  bool changed = !linked || out != outCount || event[0] != '\0' || strncmp(name, lastTool, NAME_SIZE - 1) != 0;

  linked = true;
  lastLineAt = millis();
  outCount = out;
  strncpy(lastTool, name, NAME_SIZE - 1);
  lastTool[NAME_SIZE - 1] = '\0';
  if (strcmp(event, "ALINDI") == 0) {
    lastEvent = "Son: alındı";
    startTones(TAKEN_TONES);
  } else if (strcmp(event, "GERI_KONDU") == 0) {
    lastEvent = "Son: geri kondu";
    startTones(RETURNED_TONES);
  }
  digitalWrite(LED_PIN, outCount > 0 ? HIGH : LOW);
  if (changed) drawScreen();
}

void readSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      line[lineLength] = '\0';
      if (lineLength > 0 && !lineTooLong) handleLine();
      lineLength = 0;
      lineTooLong = false;
    } else if (lineLength < LINE_SIZE - 1) {
      line[lineLength++] = c;
    } else {
      lineTooLong = true;
    }
  }
}

void setup() {
  pinMode(LED_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  Serial.begin(115200);
  display.begin();
  drawScreen();
}

void loop() {
  readSerial();
  playTones();
  if (linked && millis() - lastLineAt > SILENCE_MS) {
    linked = false;
    lastEvent = "";
    digitalWrite(LED_PIN, LOW);
    drawScreen();
  }
}
