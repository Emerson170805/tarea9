// arduino_ml_real_adaptado.ino
// SISTEMA CON MODELO REAL - ADAPTADO A TU ENTRENAMIENTO

#include <TensorFlowLite.h>
#include <NewPing.h>

// TensorFlow Lite components
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Tu modelo convertido
#include "modelo_arduino.h"

// ================= CONFIGURACIÓN HC-SR04 =================
#define TRIG_PIN 3
#define ECHO_PIN 4
#define MAX_DISTANCE 200

NewPing sonar(TRIG_PIN, ECHO_PIN, MAX_DISTANCE);

// ================= CONFIGURACIÓN PINES =================
const int LED_ALERTA_PIN = 10;
const int LED_NORMAL_PIN = 12;

// ================= TENSORFLOW LITE SETUP =================
namespace {
tflite::ErrorReporter* error_reporter = nullptr;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

const int kTensorArenaSize = 8 * 1024; // 8KB para el modelo
uint8_t tensor_arena[kTensorArenaSize];
}  // namespace

// ================= VARIABLES GLOBALES =================
float temperatura_simulada = 0.0;
float temperatura_predicha_ml = 0.0;
unsigned long ultima_medicion = 0;
const unsigned long INTERVALO_MEDICION = 3000;
const float LIMITE_TEMPERATURA = 25.0;

// ================= SETUP =================
void setup() {
  Serial.begin(9600);
  while (!Serial) {
    ; // Esperar puerto serial
  }
  
  // Configurar pines
  pinMode(LED_ALERTA_PIN, OUTPUT);
  pinMode(LED_NORMAL_PIN, OUTPUT);
  digitalWrite(LED_ALERTA_PIN, LOW);
  digitalWrite(LED_NORMAL_PIN, HIGH);
  
  // Inicializar TensorFlow Lite
  if (!inicializarTensorFlow()) {
    Serial.println("❌ Error inicializando TensorFlow Lite");
    while (1) {
      // Blink de error
      digitalWrite(LED_ALERTA_PIN, HIGH);
      delay(500);
      digitalWrite(LED_ALERTA_PIN, LOW);
      delay(500);
    }
  }
  
  Serial.println("==========================================");
  Serial.println("🧠 SISTEMA CON MODELO REAL DE ML");
  Serial.println("📦 Modelo: 5 características entrenadas");
  Serial.println("🔧 HC-SR04 como sensor principal");
  Serial.println("🎯 Límite: 25.0°C");
  Serial.println("==========================================");
  
  // Mostrar información del modelo
  mostrarInfoModelo();
}

// ================= LOOP PRINCIPAL =================
void loop() {
  unsigned long tiempo_actual = millis();
  
  if (tiempo_actual - ultima_medicion >= INTERVALO_MEDICION) {
    ultima_medicion = tiempo_actual;
    
    // 1. Medir distancia
    int distancia = medirDistancia();
    
    // 2. Simular temperatura basada en distancia
    temperatura_simulada = simularTemperaturaDesdeDistancia(distancia);
    
    // 3. Generar características para el modelo ML
    float features[5] = generarCaracteristicasML(distancia);
    
    // 4. Predecir con modelo ML real
    temperatura_predicha_ml = predecirConModeloML(features);
    
    // 5. Mostrar resultados
    mostrarResultados(distancia, features);
    
    // 6. Controlar alertas
    controlarAlertas();
  }
  
  procesarComandosSerial();
  delay(100);
}

// ================= INICIALIZAR TENSORFLOW LITE =================
bool inicializarTensorFlow() {
  Serial.println("🔄 Inicializando TensorFlow Lite...");
  
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;
  
  // Cargar modelo desde el array
  model = tflite::GetModel(model_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    TF_LITE_REPORT_ERROR(error_reporter,
                        "Version del modelo (%d) no coincide con soporte (%d).",
                        model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }
  
  // Resolver operaciones
  static tflite::AllOpsResolver resolver;
  
  // Crear interprete
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;
  
  // Asignar memoria
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    TF_LITE_REPORT_ERROR(error_reporter, "AllocateTensors() failed");
    return false;
  }
  
  // Obtener punteros a tensores
  input = interpreter->input(0);
  output = interpreter->output(0);
  
  Serial.println("✅ TensorFlow Lite inicializado correctamente");
  return true;
}

// ================= GENERAR CARACTERÍSTICAS PARA EL MODELO =================
float* generarCaracteristicasML(int distancia_cm) {
  static float features[5];
  
  // 1. hora_dia: Simular hora del día basada en tiempo de ejecución
  // 24 horas comprimidas en 24 minutos de simulación
  unsigned long segundos_total = millis() / 1000;
  int hora_simulada = (segundos_total / 60) % 24; // 0-23 horas
  features[0] = (float)hora_simulada;
  
  // 2. temporada: Simular estación del año (cambia cada 2 minutos)
  int temporada_simulada = (segundos_total / 120) % 4; // 0-3 (invierno, primavera, verano, otoño)
  features[1] = (float)temporada_simulada;
  
  // 3. capacidad_almacen: Simular llenado del almacén (0.3-1.0)
  // Basado en distancia - objeto cerca = almacén más lleno
  float capacidad = map(constrain(distancia_cm, 10, 150), 10, 150, 100, 30) / 100.0;
  features[2] = capacidad;
  
  // 4. actividad_personas: Simular actividad (0.1-0.8)
  // Más actividad cuando el objeto está a distancia media
  float actividad = 0.0;
  if (distancia_cm < 20) actividad = 0.8; // Muy cerca = mucha actividad
  else if (distancia_cm < 80) actividad = 0.5; // Distancia media = actividad normal
  else actividad = 0.2; // Lejos = poca actividad
  
  // Agregar variación aleatoria
  actividad += (random(-10, 10) / 100.0);
  actividad = constrain(actividad, 0.1, 0.8);
  features[3] = actividad;
  
  // 5. temperatura_externa: Simular temperatura ambiente externa
  // Basada en hora del día y estación
  float temp_base = 20.0;
  float variacion_hora = 5.0 * sin(2 * PI * hora_simulada / 24.0);
  float variacion_temporada = temporada_simulada * 3.0;
  float temp_externa = temp_base + variacion_hora + variacion_temporada + (random(-20, 20) / 10.0);
  features[4] = temp_externa;
  
  return features;
}

// ================= SIMULAR TEMPERATURA DESDE DISTANCIA =================
float simularTemperaturaDesdeDistancia(int distancia_cm) {
  // Esta es la temperatura "real" simulada que el modelo tratará de predecir
  // Basada en las mismas características pero con lógica diferente
  
  float temperatura;
  
  if (distancia_cm <= 10) {
    temperatura = 35.0 - (distancia_cm * 0.3);
  } else if (distancia_cm <= 50) {
    temperatura = 32.0 - ((distancia_cm - 10) * 0.15);
  } else if (distancia_cm <= 150) {
    temperatura = 25.0 - ((distancia_cm - 50) * 0.07);
  } else {
    temperatura = 18.0 + (random(0, 20) / 10.0);
  }
  
  // Agregar ruido
  temperatura += (random(-15, 15) / 10.0);
  temperatura = constrain(temperatura, 15.0, 40.0);
  
  return temperatura;
}

// ================= MEDIR DISTANCIA =================
int medirDistancia() {
  unsigned int distancia_cm = sonar.ping_cm();
  
  if (distancia_cm == 0) {
    distancia_cm = 100; // Valor por defecto
  }
  
  // Variación para simular movimiento
  distancia_cm += random(-5, 5);
  distancia_cm = constrain(distancia_cm, 2, MAX_DISTANCE);
  
  return distancia_cm;
}

// ================= PREDECIR CON MODELO ML REAL =================
float predecirConModeloML(float* features) {
  // Copiar características al tensor de entrada
  for (int i = 0; i < 5; i++) {
    input->data.f[i] = features[i];
  }
  
  // Ejecutar inferencia
  TfLiteStatus invoke_status = interpreter->Invoke();
  if (invoke_status != kTfLiteOk) {
    Serial.println("❌ Error en inferencia del modelo");
    return temperatura_simulada; // Fallback a temperatura simulada
  }
  
  // Obtener predicción
  float prediccion = output->data.f[0];
  
  return prediccion;
}

// ================= MOSTRAR RESULTADOS =================
void mostrarResultados(int distancia, float* features) {
  Serial.print("🕒 T: ");
  Serial.print(millis() / 1000);
  Serial.print("s");
  
  Serial.print(" | 📍 Dist: ");
  Serial.print(distancia);
  Serial.print("cm");
  
  Serial.print(" | 🌡️ Actual: ");
  Serial.print(temperatura_simulada, 1);
  Serial.print("°C");
  
  Serial.print(" | 🔮 ML: ");
  Serial.print(temperatura_predicha_ml, 1);
  Serial.print("°C");
  
  // Mostrar características (debug)
  Serial.print(" | [");
  Serial.print((int)features[0]); // hora
  Serial.print("h,");
  Serial.print((int)features[1]); // temporada
  Serial.print("s,");
  Serial.print(features[2], 1); // capacidad
  Serial.print("c]");
}

// ================= CONTROLAR ALERTAS =================
void controlarAlertas() {
  bool alerta_actual = temperatura_simulada > LIMITE_TEMPERATURA;
  bool alerta_ml = temperatura_predicha_ml > LIMITE_TEMPERATURA;
  
  if (alerta_actual && alerta_ml) {
    Serial.println(" 🚨 ALERTA CRÍTICA (ML+Actual)!");
    digitalWrite(LED_ALERTA_PIN, HIGH);
    digitalWrite(LED_NORMAL_PIN, LOW);
  } else if (alerta_ml) {
    Serial.println(" ⚠️  ALERTA ML (Predicción)!");
    digitalWrite(LED_ALERTA_PIN, HIGH);
    digitalWrite(LED_NORMAL_PIN, HIGH); // Naranja
  } else if (alerta_actual) {
    Serial.println(" 🔥 ALERTA Actual!");
    digitalWrite(LED_ALERTA_PIN, HIGH);
    digitalWrite(LED_NORMAL_PIN, LOW);
  } else {
    Serial.println(" ✅ Normal");
    digitalWrite(LED_ALERTA_PIN, LOW);
    digitalWrite(LED_NORMAL_PIN, HIGH);
  }
}

// ================= MOSTRAR INFORMACIÓN DEL MODELO =================
void mostrarInfoModelo() {
  Serial.println("📊 INFORMACIÓN DEL MODELO CARGADO:");
  Serial.print("  🎯 Características: 5");
  Serial.print("  💾 Memoria arena: ");
  Serial.print(kTensorArenaSize);
  Serial.println(" bytes");
  Serial.print("  📏 Tamaño modelo: ");
  Serial.print(model_tflite_len);
  Serial.println(" bytes");
  Serial.println("  🔢 Características: [hora, temporada, capacidad, actividad, temp_externa]");
}

// ================= PROCESAR COMANDOS SERIALES =================
void procesarComandosSerial() {
  if (Serial.available() > 0) {
    String comando = Serial.readStringUntil('\n');
    comando.trim();
    
    if (comando == "ESTADO") {
      mostrarEstadoCompleto();
    } else if (comando == "FEATURES") {
      mostrarFeaturesDetalladas();
    } else if (comando == "MODELO") {
      mostrarInfoModelo();
    } else if (comando == "DATOS") {
      enviarDatosEstructurados();
    }
  }
}

// ================= MOSTRAR ESTADO COMPLETO =================
void mostrarEstadoCompleto() {
  Serial.println();
  Serial.println("====== ESTADO COMPLETO SISTEMA ML ======");
  Serial.print("🌡️  Temp Actual: ");
  Serial.print(temperatura_simulada, 2);
  Serial.println("°C");
  Serial.print("🔮 Temp ML Pred: ");
  Serial.print(temperatura_predicha_ml, 2);
  Serial.println("°C");
  Serial.print("📊 Diferencia: ");
  Serial.print(abs(temperatura_simulada - temperatura_predicha_ml), 2);
  Serial.println("°C");
  Serial.print("🎯 Límite: ");
  Serial.print(LIMITE_TEMPERATURA, 1);
  Serial.println("°C");
  Serial.println("========================================");
}

// ================= MOSTRAR FEATURES DETALLADAS =================
void mostrarFeaturesDetalladas() {
  int distancia = medirDistancia();
  float* features = generarCaracteristicasML(distancia);
  
  Serial.println();
  Serial.println("====== CARACTERÍSTICAS ML ======");
  Serial.print("1. Hora del día: ");
  Serial.print((int)features[0]);
  Serial.println(" h");
  Serial.print("2. Temporada: ");
  Serial.print((int)features[1]);
  Serial.println(" (0:inv, 1:prim, 2:ver, 3:oto)");
  Serial.print("3. Capacidad almacén: ");
  Serial.print(features[2], 2);
  Serial.println(" (0.3-1.0)");
  Serial.print("4. Actividad personas: ");
  Serial.print(features[3], 2);
  Serial.println(" (0.1-0.8)");
  Serial.print("5. Temp externa: ");
  Serial.print(features[4], 1);
  Serial.println("°C");
  Serial.println("================================");
}

// ================= ENVIAR DATOS ESTRUCTURADOS =================
void enviarDatosEstructurados() {
  int distancia = medirDistancia();
  float* features = generarCaracteristicasML(distancia);
  
  Serial.println();
  Serial.println("=== DATOS ML ESTRUCTURADOS ===");
  Serial.print("TIMESTAMP:");
  Serial.println(millis());
  Serial.print("DISTANCE:");
  Serial.println(distancia);
  Serial.print("TEMP_ACTUAL:");
  Serial.println(temperatura_simulada, 4);
  Serial.print("TEMP_ML:");
  Serial.println(temperatura_predicha_ml, 4);
  Serial.print("FEATURE_HORA:");
  Serial.println(features[0], 2);
  Serial.print("FEATURE_TEMPORADA:");
  Serial.println(features[1], 2);
  Serial.print("FEATURE_CAPACIDAD:");
  Serial.println(features[2], 4);
  Serial.print("FEATURE_ACTIVIDAD:");
  Serial.println(features[3], 4);
  Serial.print("FEATURE_TEMP_EXTERNA:");
  Serial.println(features[4], 2);
  Serial.print("MODELO_ACTIVO:true");
  Serial.println();
  Serial.println("==============================");
}