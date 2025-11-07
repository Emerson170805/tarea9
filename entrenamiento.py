# modelo_temperatura_ml.py
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

class ModeloTemperaturaML:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.history = None
    
    def generar_datos_entrenamiento(self):
        """Genera datos sintéticos para entrenamiento"""
        print("🛠️ Generando datos de entrenamiento...")
        
        # Simular condiciones de almacén
        np.random.seed(42)
        n_samples = 1000
        
        # Características que afectan la temperatura
        hora_dia = np.random.randint(0, 24, n_samples)
        temporada = np.random.choice([0, 1, 2, 3], n_samples)  # 0: invierno, 1: primavera, etc.
        capacidad_almacen = np.random.uniform(0.3, 1.0, n_samples)
        actividad_personas = np.random.uniform(0.1, 0.8, n_samples)
        temperatura_externa = np.random.normal(20, 8, n_samples)
        
        # Calcular temperatura interna (objetivo)
        # Fórmula simplificada para simulación
        temp_interna = (
            temperatura_externa * 0.7 +
            hora_dia * 0.3 +
            temporada * 2.0 +
            capacidad_almacen * 3.0 +
            actividad_personas * 5.0 +
            np.random.normal(0, 1.5, n_samples)
        )
        
        # Crear DataFrame
        datos = pd.DataFrame({
            'hora_dia': hora_dia,
            'temporada': temporada,
            'capacidad_almacen': capacidad_almacen,
            'actividad_personas': actividad_personas,
            'temperatura_externa': temperatura_externa,
            'temperatura_interna': temp_interna
        })
        
        return datos
    
    def crear_entrenar_modelo(self):
        """Crea y entrena el modelo de ML"""
        print("🧠 Creando y entrenando modelo de Machine Learning...")
        
        # Generar datos
        datos = self.generar_datos_entrenamiento()
        
        # Preparar características y objetivo
        X = datos.drop('temperatura_interna', axis=1)
        y = datos['temperatura_interna']
        
        # Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Escalar características
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Crear modelo
        self.model = tf.keras.Sequential([
            tf.keras.layers.Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation='relu'),
            tf.keras.layers.Dense(1)  # Salida: temperatura predicha
        ])
        
        # Compilar modelo
        self.model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
        
        # Entrenar modelo
        self.history = self.model.fit(
            X_train_scaled, y_train,
            epochs=100,
            batch_size=32,
            validation_split=0.2,
            verbose=1
        )
        
        # Evaluar modelo
        test_loss, test_mae = self.model.evaluate(X_test_scaled, y_test, verbose=0)
        print(f"✅ Modelo entrenado - Pérdida: {test_loss:.4f}, MAE: {test_mae:.4f}")
        
        return X_test_scaled, y_test
    
    def convertir_tensorflow_lite(self):
        """Convierte el modelo a TensorFlow Lite"""
        print("🔄 Convirtiendo modelo a TensorFlow Lite...")
        
        # Convertir a TensorFlow Lite
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        
        # Guardar modelo
        with open('modelo_temperatura.tflite', 'wb') as f:
            f.write(tflite_model)
        
        # Guardar scaler
        joblib.dump(self.scaler, 'scaler_temperatura.pkl')
        
        print("✅ Modelo convertido y guardado como 'modelo_temperatura.tflite'")
        
        return tflite_model
    
    def visualizar_entrenamiento(self):
        """Visualiza el proceso de entrenamiento"""
        if self.history is None:
            print("❌ No hay historial de entrenamiento para visualizar")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Gráfico de pérdida
        ax1.plot(self.history.history['loss'], label='Pérdida Entrenamiento')
        ax1.plot(self.history.history['val_loss'], label='Pérdida Validación')
        ax1.set_title('Evolución de la Pérdida durante el Entrenamiento')
        ax1.set_xlabel('Época')
        ax1.set_ylabel('Pérdida (MSE)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Gráfico de MAE
        ax2.plot(self.history.history['mae'], label='MAE Entrenamiento')
        ax2.plot(self.history.history['val_mae'], label='MAE Validación')
        ax2.set_title('Evolución del MAE durante el Entrenamiento')
        ax2.set_xlabel('Época')
        ax2.set_ylabel('Error Absoluto Medio (MAE)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('entrenamiento_modelo.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def probar_prediccion(self, X_test, y_test):
        """Prueba el modelo con datos de test"""
        print("🧪 Probando predicciones del modelo...")
        
        # Hacer predicciones
        predicciones = self.model.predict(X_test)
        
        # Visualizar resultados
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, predicciones, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Temperatura Real (°C)')
        plt.ylabel('Temperatura Predicha (°C)')
        plt.title('Predicciones vs Valores Reales')
        plt.grid(True, alpha=0.3)
        
        # Calcular métricas
        mae = np.mean(np.abs(predicciones.flatten() - y_test))
        mse = np.mean((predicciones.flatten() - y_test) ** 2)
        
        plt.text(0.05, 0.95, f'MAE: {mae:.2f}°C\nMSE: {mse:.2f}', 
                transform=plt.gca().transAxes, bbox=dict(boxstyle="round", facecolor='wheat'))
        
        plt.savefig('predicciones_modelo.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return predicciones

# Ejecutar entrenamiento y conversión
if __name__ == "__main__":
    ml_model = ModeloTemperaturaML()
    
    # Entrenar modelo
    X_test, y_test = ml_model.crear_entrenar_modelo()
    
    # Visualizar entrenamiento
    ml_model.visualizar_entrenamiento()
    
    # Probar predicciones
    ml_model.probar_prediccion(X_test, y_test)
    
    # Convertir a TensorFlow Lite
    ml_model.convertir_tensorflow_lite()