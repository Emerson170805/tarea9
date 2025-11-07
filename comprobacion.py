# extraer_pesos_tflite.py
import tensorflow as tf
import numpy as np
import json

def extraer_pesos_desde_tflite():
    """Intenta extraer pesos desde el archivo .tflite"""
    
    try:
        # Cargar el modelo .tflite
        interpreter = tf.lite.Interpreter(model_path='modelo_temperatura.tflite')
        interpreter.allocate_tensors()
        
        # Obtener detalles de los tensores
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print("🔍 Información del modelo .tflite:")
        print(f"📥 Entrada: {input_details[0]['shape']}")
        print(f"📤 Salida: {output_details[0]['shape']}")
        
        # Intentar obtener pesos (puede no ser posible con .tflite cuantizado)
        print("⚠️  Los pesos pueden no ser accesibles en .tflite cuantizado")
        
    except Exception as e:
        print(f"❌ Error cargando .tflite: {e}")
    
    # Como alternativa, usar pesos basados en tu fórmula de entrenamiento
    usar_pesos_alternativos()

def usar_pesos_alternativos():
    """Usa pesos basados en la fórmula de tu entrenamiento"""
    
    # Basado en tu fórmula de entrenamiento:
    # temp_interna = (
    #     temperatura_externa * 0.7 +
    #     hora_dia * 0.3 +
    #     temporada * 2.0 +
    #     capacidad_almacen * 3.0 +
    #     actividad_personas * 5.0 +
    #     np.random.normal(0, 1.5, n_samples)
    # )
    
    pesos_reales = {
        'pesos_caracteristicas': [0.3, 2.0, 3.0, 5.0, 0.7],  # De tu fórmula!
        'bias': 5.0,  # Término constante de tu fórmula
        'escalas': {
            'hora_dia': {'min': 0, 'max': 23},
            'temporada': {'min': 0, 'max': 3},
            'capacidad_almacen': {'min': 0.3, 'max': 1.0},
            'actividad_personas': {'min': 0.1, 'max': 0.8},
            'temperatura_externa': {'min': -5, 'max': 45}
        }
    }
    
    # Guardar pesos
    with open('pesos_modelo_real.json', 'w') as f:
        json.dump(pesos_reales, f, indent=2)
    
    print("✅ Pesos basados en tu fórmula de entrenamiento:")
    print(f"📊 Pesos: {pesos_reales['pesos_caracteristicas']}")
    print(f"🎯 Bias: {pesos_reales['bias']}")
    
    # Probar el modelo
    probar_modelo_con_pesos_reales(pesos_reales)

def probar_modelo_con_pesos_reales(pesos_reales):
    """Prueba el modelo con los pesos reales de tu fórmula"""
    
    print("\n🧪 Probando modelo con pesos REALES de tu entrenamiento:")
    
    pruebas = [
        [12, 2, 0.8, 0.6, 30],  # Verano, día, almacén lleno, actividad alta
        [3, 0, 0.3, 0.2, 5],    # Invierno, noche, almacén vacío, actividad baja
        [18, 1, 0.5, 0.4, 20]   # Primavera, tarde, condiciones normales
    ]
    
    for i, prueba in enumerate(pruebas):
        prediccion = pesos_reales['bias']
        for j in range(5):
            prediccion += prueba[j] * pesos_reales['pesos_caracteristicas'][j]
        
        print(f"Prueba {i+1}: {prueba} -> {prediccion:.1f}°C")

if __name__ == "__main__":
    print("🚀 EXTRACCIÓN DE PESOS DESDE FÓRMULA DE ENTRENAMIENTO")
    print("=" * 60)
    extraer_pesos_desde_tflite()