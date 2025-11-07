# convertir_modelo_para_arduino.py
import tensorflow as tf
import numpy as np
import os

def convertir_y_embeber_modelo():
    """Convierte el modelo .tflite a formato C para Arduino"""
    
    # Verificar que el modelo existe
    if not os.path.exists('modelo_temperatura.tflite'):
        print("❌ Error: No se encuentra 'modelo_temperatura.tflite'")
        print("💡 Ejecuta primero modelo_temperatura_ml.py")
        return None
    
    # Cargar el modelo .tflite
    print("📦 Cargando modelo .tflite...")
    with open('modelo_temperatura.tflite', 'rb') as f:
        tflite_model = f.read()
    
    print(f"✅ Modelo cargado: {len(tflite_model)} bytes")
    
    # Convertir a array de C
    print("🔄 Convirtiendo a formato C para Arduino...")
    
    # Crear array hexadecimal
    hex_array = []
    for i, byte in enumerate(tflite_model):
        hex_array.append(f"0x{byte:02x}")
    
    # Dividir en líneas para mejor legibilidad
    lines = []
    for i in range(0, len(hex_array), 12):
        line = ", ".join(hex_array[i:i+12])
        lines.append(f"  {line}")
    
    # Crear código C
    c_code = f"""// modelo_arduino.h - GENERADO AUTOMÁTICAMENTE
// Modelo TensorFlow Lite para sistema de monitoreo de temperatura

#ifndef MODELO_ARDUINO_H
#define MODELO_ARDUINO_H

#include <cstdint>

// Datos del modelo TensorFlow Lite
const unsigned char model_tflite[] = {{
{",\n".join(lines)}
}};

const int model_tflite_len = {len(tflite_model)};

// Información sobre las características esperadas por el modelo
// Características: [hora_dia, temporada, capacidad_almacen, actividad_personas, temperatura_externa]
// El modelo fue entrenado con estos datos:
// - hora_dia: 0-23 (hora del día)
// - temporada: 0-3 (0:invierno, 1:primavera, 2:verano, 3:otoño)
// - capacidad_almacen: 0.3-1.0
// - actividad_personas: 0.1-0.8  
// - temperatura_externa: ~N(20, 8)

#endif
"""
    
    # Guardar archivo .h
    with open('modelo_arduino.h', 'w') as f:
        f.write(c_code)
    
    print("✅ Archivo 'modelo_arduino.h' generado correctamente")
    print(f"📊 Tamaño del modelo: {len(tflite_model)} bytes")
    
    # Probar el modelo cargado
    probar_modelo_tflite(tflite_model)
    
    return tflite_model

def probar_modelo_tflite(tflite_model):
    """Prueba que el modelo se pueda cargar correctamente"""
    print("🧪 Probando carga del modelo...")
    
    try:
        # Cargar el interprete
        interpreter = tf.lite.Interpreter(model_content=tflite_model)
        interpreter.allocate_tensors()
        
        # Obtener detalles de entrada/salida
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print("✅ Modelo cargado correctamente en TensorFlow Lite")
        print(f"📥 Entrada: {input_details[0]['shape']} (tipo: {input_details[0]['dtype']})")
        print(f"📤 Salida: {output_details[0]['shape']} (tipo: {output_details[0]['dtype']})")
        print(f"🔢 Características esperadas: {input_details[0]['shape'][1]}")
        
    except Exception as e:
        print(f"❌ Error probando modelo: {e}")

if __name__ == "__main__":
    print("🚀 CONVERSIÓN DE MODELO PARA ARDUINO")
    print("=" * 50)
    convertir_y_embeber_modelo()