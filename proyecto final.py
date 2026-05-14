import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix
import seaborn as sns
import pandas as pd
import os


class RedNeuronalMulticapa:
    """
    Red Neuronal Multicapa (MLP) entrenada con el algoritmo de Levenberg-Marquardt
    """
    
    def __init__(self, capas, activacion='sigmoid', tasa_aprendizaje=0.01):
        """
        Inicializa la red neuronal
        
        Parámetros:
        -----------
        capas : list
            Lista con el número de neuronas en cada capa
            Ej: [2, 4, 8, 1] crea red con entrada 2, capas ocultas 4 y 8, salida 1
        activacion : str
            Función de activación: 'sigmoid', 'relu', 'tanh'
        tasa_aprendizaje : float
            Tasa de aprendizaje inicial
        """
        self.capas = capas
        self.activacion = activacion
        self.tasa_aprendizaje = tasa_aprendizaje
        self.pesos = []
        self.sesgos = []
        self.historial_perdida = []
        self.historial_validacion = []
        
        # Inicializar pesos y sesgos
        self._inicializar_pesos()
    
    def _inicializar_pesos(self):
        """Inicializa pesos y sesgos con distribución normal"""
        self.pesos = []
        self.sesgos = []
        
        for i in range(len(self.capas) - 1):
            # Inicialización Xavier/Glorot
            limite = np.sqrt(6 / (self.capas[i] + self.capas[i + 1]))
            peso = np.random.uniform(-limite, limite, (self.capas[i], self.capas[i + 1]))
            sesgo = np.zeros((1, self.capas[i + 1]))
            
            self.pesos.append(peso)
            self.sesgos.append(sesgo)
    
    def _funciones_activacion(self, z, tipo='sigmoid'):
        """
        Calcula la función de activación
        """
        if tipo == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        elif tipo == 'relu':
            return np.maximum(0, z)
        elif tipo == 'tanh':
            return np.tanh(z)
        else:
            return z
    
    def _derivada_activacion(self, z, a, tipo='sigmoid'):
        """
        Calcula la derivada de la función de activación
        """
        if tipo == 'sigmoid':
            return a * (1 - a)
        elif tipo == 'relu':
            return (z > 0).astype(float)
        elif tipo == 'tanh':
            return 1 - a**2
        else:
            return np.ones_like(a)
    
    def propagacion_adelante(self, X):
        """
        Realiza la propagación hacia adelante
        
        Retorna:
        --------
        activaciones : list
            Activaciones de todas las capas
        z_values : list
            Valores pre-activación de todas las capas
        """
        activaciones = [X]
        z_values = []
        
        for i in range(len(self.pesos)):
            z = np.dot(activaciones[-1], self.pesos[i]) + self.sesgos[i]
            z_values.append(z)
            
            # Última capa con activación lineal (regresión)
            if i == len(self.pesos) - 1:
                a = z
            else:
                a = self._funciones_activacion(z, self.activacion)
            
            activaciones.append(a)
        
        return activaciones, z_values
    
    def propagacion_atras(self, X, y, activaciones, z_values):
        """
        Calcula los gradientes usando retropropagación
        """
        m = X.shape[0]
        gradientes_w = []
        gradientes_b = []
        
        # Error en la salida (para regresión)
        delta = (activaciones[-1] - y)
        
        # Retropropagación
        for i in range(len(self.pesos) - 1, -1, -1):
            # Gradientes
            grad_w = np.dot(activaciones[i].T, delta) / m
            grad_b = np.sum(delta, axis=0, keepdims=True) / m
            
            gradientes_w.insert(0, grad_w)
            gradientes_b.insert(0, grad_b)
            
            if i > 0:
                # Propagar el error hacia atrás
                delta = np.dot(delta, self.pesos[i].T)
                derivada = self._derivada_activacion(z_values[i - 1], 
                                                     activaciones[i], 
                                                     self.activacion)
                delta = delta * derivada
        
        return gradientes_w, gradientes_b
    
    def vectorizar_parametros(self):
        """Convierte pesos y sesgos a un vector 1D"""
        vector = []
        for w, b in zip(self.pesos, self.sesgos):
            vector.append(w.flatten())
            vector.append(b.flatten())
        return np.concatenate(vector)
    
    def desvectorizar_parametros(self, vector):
        """Convierte un vector 1D a pesos y sesgos"""
        pesos = []
        sesgos = []
        idx = 0
        
        for i in range(len(self.capas) - 1):
            filas, columnas = self.capas[i], self.capas[i + 1]
            
            # Extraer peso
            num_elementos = filas * columnas
            w = vector[idx:idx + num_elementos].reshape(filas, columnas)
            idx += num_elementos
            pesos.append(w)
            
            # Extraer sesgo
            num_elementos = columnas
            b = vector[idx:idx + num_elementos].reshape(1, columnas)
            idx += num_elementos
            sesgos.append(b)
        
        return pesos, sesgos
    
    def calcular_perdida(self, X, y):
        """Calcula el error cuadrático medio"""
        activaciones, _ = self.propagacion_adelante(X)
        y_pred = activaciones[-1]
        mse = np.mean((y_pred - y)**2)
        return mse
    
    def funcion_residuos(self, parametros, X, y):
        """
        Función de residuos para Levenberg-Marquardt
        Usada por least_squares de scipy
        """
        # Restaurar pesos y sesgos
        pesos_temp, sesgos_temp = self.desvectorizar_parametros(parametros)
        pesos_orig = self.pesos.copy()
        sesgos_orig = self.sesgos.copy()
        
        self.pesos = pesos_temp
        self.sesgos = sesgos_temp
        
        # Predicción
        activaciones, _ = self.propagacion_adelante(X)
        y_pred = activaciones[-1]
        
        # Restaurar pesos originales
        self.pesos = pesos_orig
        self.sesgos = sesgos_orig
        
        # Residuos
        residuos = (y_pred - y).flatten()
        return residuos
    
    def entrenar_levenberg_marquardt(self, X_train, y_train, X_val=None, y_val=None, 
                                      epocas=100, tamaño_lote=None, verbose=True):
        """
        Entrena la red neuronal usando Levenberg-Marquardt (least_squares de scipy)
        
        Parámetros:
        -----------
        X_train : array
            Datos de entrenamiento
        y_train : array
            Etiquetas de entrenamiento
        X_val : array
            Datos de validación (opcional)
        y_val : array
            Etiquetas de validación (opcional)
        epocas : int
            Número de épocas de entrenamiento
        tamaño_lote : int
            Tamaño de mini-lotes (None = batch completo)
        verbose : bool
            Mostrar progreso
        """
        
        if tamaño_lote is None:
            tamaño_lote = X_train.shape[0]
        
        num_muestras = X_train.shape[0]
        num_lotes = int(np.ceil(num_muestras / tamaño_lote))
        
        for epoca in range(epocas):
            # Mezclar datos
            indices = np.random.permutation(num_muestras)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            perdida_epoca = 0
            
            # Procesar mini-lotes
            for lote in range(num_lotes):
                inicio = lote * tamaño_lote
                fin = min(inicio + tamaño_lote, num_muestras)
                
                X_lote = X_shuffled[inicio:fin]
                y_lote = y_shuffled[inicio:fin]
                
                # Obtener parámetros iniciales
                parametros_init = self.vectorizar_parametros()
                
                # Levenberg-Marquardt usando least_squares
                resultado = least_squares(
                    self.funcion_residuos,
                    parametros_init,
                    args=(X_lote, y_lote),
                    max_nfev=1,  # Una iteración de Levenberg-Marquardt
                    verbose=0
                )
                
                # Actualizar pesos y sesgos
                self.pesos, self.sesgos = self.desvectorizar_parametros(resultado.x)
                
                # Calcular pérdida del lote
                perdida_lote = self.calcular_perdida(X_lote, y_lote)
                perdida_epoca += perdida_lote
            
            # Promedio de pérdida de la época
            perdida_epoca /= num_lotes
            self.historial_perdida.append(perdida_epoca)
            
            # Validación
            if X_val is not None and y_val is not None:
                perdida_val = self.calcular_perdida(X_val, y_val)
                self.historial_validacion.append(perdida_val)
            
            if verbose and (epoca + 1) % max(1, epocas // 10) == 0:
                if X_val is not None and y_val is not None:
                    print(f"Época {epoca + 1}/{epocas} - Pérdida: {perdida_epoca:.6f} - "
                          f"Pérdida Validación: {perdida_val:.6f}")
                else:
                    print(f"Época {epoca + 1}/{epocas} - Pérdida: {perdida_epoca:.6f}")
    
    def predecir(self, X):
        """Realiza predicciones"""
        activaciones, _ = self.propagacion_adelante(X)
        return activaciones[-1]
    
    def evaluar(self, X, y):
        """Evalúa la red neuronal"""
        y_pred = self.predecir(X)
        mse = mean_squared_error(y, y_pred)
        rmse = np.sqrt(mse)
        return {'mse': mse, 'rmse': rmse}


# ==================== FUNCIONES PARA CARGAR DATOS ====================

def cargar_datos_csv(nombre_archivo):
    """
    Carga datos desde un archivo CSV
    
    El archivo CSV debe tener:
    - Última columna: valores objetivo (y)
    - Otras columnas: características (X)
    
    Parámetros:
    -----------
    nombre_archivo : str
        Ruta del archivo CSV
    
    Retorna:
    --------
    X : array
        Características
    y : array
        Valores objetivo
    """
    try:
        df = pd.read_csv(nombre_archivo)
        print(f"\n✓ Archivo '{nombre_archivo}' cargado correctamente")
        print(f"  Dimensiones: {df.shape[0]} filas, {df.shape[1]} columnas")
        
        # La última columna es el objetivo (y)
        y = df.iloc[:, -1].values.reshape(-1, 1)
        X = df.iloc[:, :-1].values
        
        print(f"  Características (X): {X.shape}")
        print(f"  Objetivo (y): {y.shape}")
        
        return X, y
    except FileNotFoundError:
        print(f"❌ Error: El archivo '{nombre_archivo}' no existe")
        return None, None
    except Exception as e:
        print(f"❌ Error al leer el archivo: {e}")
        return None, None


def entrada_datos_manual():
    """
    Permite al usuario ingresar datos manualmente
    
    Retorna:
    --------
    X : array
        Características
    y : array
        Valores objetivo
    """
    print("\n" + "="*60)
    print("ENTRADA MANUAL DE DATOS")
    print("="*60)
    
    datos = []
    
    try:
        num_muestras = int(input("\n¿Cuántas muestras deseas agregar? "))
        num_caracteristicas = int(input("¿Cuántas características tiene cada muestra? "))
        
        print(f"\nIngresa {num_muestras} muestras con {num_caracteristicas} características cada una")
        print("(Última entrada será el valor objetivo)\n")
        
        for i in range(num_muestras):
            print(f"Muestra {i+1}:")
            fila = []
            for j in range(num_caracteristicas):
                valor = float(input(f"  Característica {j+1}: "))
                fila.append(valor)
            
            # Último valor es el objetivo
            objetivo = float(input(f"  Valor objetivo (y): "))
            fila.append(objetivo)
            datos.append(fila)
        
        # Convertir a arrays
        X = np.array(datos)[:, :-1]
        y = np.array(datos)[:, -1].reshape(-1, 1)
        
        print(f"\n✓ Datos ingresados correctamente")
        print(f"  Total de muestras: {X.shape[0]}")
        print(f"  Características: {X.shape[1]}")
        
        return X, y
    
    except ValueError:
        print("\n❌ Error: Debes ingresar valores numéricos")
        return None, None
    except KeyboardInterrupt:
        print("\n❌ Entrada cancelada")
        return None, None


def crear_archivo_csv_ejemplo():
    """
    Crea un archivo CSV de ejemplo para que el usuario lo use como referencia
    """
    # Generar datos de ejemplo
    np.random.seed(42)
    X_ejemplo, y_ejemplo = make_regression(n_samples=100, n_features=5, 
                                          n_informative=3, noise=10, random_state=42)
    
    # Crear DataFrame
    df = pd.DataFrame(X_ejemplo, columns=[f'caracteristica_{i+1}' for i in range(5)])
    df['objetivo'] = y_ejemplo
    
    # Guardar
    archivo = 'datos_ejemplo.csv'
    df.to_csv(archivo, index=False)
    print(f"✓ Archivo de ejemplo '{archivo}' creado")
    print(f"  Puedes usar este archivo como referencia para tu formato de datos")


def seleccionar_fuente_datos():
    """
    Menú para que el usuario elija cómo cargar los datos
    
    Retorna:
    --------
    X : array
        Características
    y : array
        Valores objetivo
    """
    print("\n" + "="*60)
    print("SELECCIONAR FUENTE DE DATOS")
    print("="*60)
    print("\n1. Cargar desde archivo CSV")
    print("2. Entrada manual de datos")
    print("3. Datos generados automáticamente (por defecto)")
    print("4. Crear archivo de ejemplo (datos_ejemplo.csv)")
    
    opcion = input("\nElige una opción (1-4): ").strip()
    
    if opcion == '1':
        nombre_archivo = input("Ingresa el nombre del archivo CSV: ").strip()
        X, y = cargar_datos_csv(nombre_archivo)
        if X is not None:
            return X, y
        else:
            print("Usando datos generados automáticamente...")
            return None, None
    
    elif opcion == '2':
        X, y = entrada_datos_manual()
        if X is not None:
            return X, y
        else:
            print("Usando datos generados automáticamente...")
            return None, None
    
    elif opcion == '4':
        crear_archivo_csv_ejemplo()
        print("\nTienes que volver a ejecutar el programa y elegir la opción 1")
        print("para cargar el archivo de ejemplo")
        return None, None
    
    else:
        print("Usando datos generados automáticamente...")
        return None, None


def ejemplo_regresion():
    """Ejemplo con un problema de regresión"""
    print("=" * 60)
    print("EJEMPLO: REGRESIÓN CON RED NEURONAL MULTICAPA")
    print("=" * 60)
    
    # Permitir al usuario seleccionar la fuente de datos
    X, y = seleccionar_fuente_datos()
    
    # Si no se cargan datos, generar automáticamente
    if X is None or y is None:
        print("\n" + "="*60)
        print("Generando datos automáticamente...")
        print("="*60)
        X, y = make_regression(n_samples=200, n_features=10, n_informative=5, 
                               noise=20, random_state=42)
        y = y.reshape(-1, 1)
        print(f"✓ Datos generados: {X.shape[0]} muestras, {X.shape[1]} características")
    
    # Normalizar datos
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    # Dividir en entrenamiento y validación
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    
    # Crear red neuronal
    red = RedNeuronalMulticapa(capas=[10, 16, 8, 1], activacion='relu')
    
    # Entrenar con Levenberg-Marquardt
    print("\nEntrenando con Levenberg-Marquardt...")
    red.entrenar_levenberg_marquardt(X_train, y_train, X_val, y_val, 
                                      epocas=50, tamaño_lote=32, verbose=True)
    
    # Evaluar
    print("\n" + "=" * 60)
    print("RESULTADOS")
    print("=" * 60)
    
    resultados_train = red.evaluar(X_train, y_train)
    resultados_val = red.evaluar(X_val, y_val)
    
    print(f"\nEntrenamiento:")
    print(f"  MSE: {resultados_train['mse']:.6f}")
    print(f"  RMSE: {resultados_train['rmse']:.6f}")
    
    print(f"\nValidación:")
    print(f"  MSE: {resultados_val['mse']:.6f}")
    print(f"  RMSE: {resultados_val['rmse']:.6f}")
    
    # Visualizar
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(red.historial_perdida, label='Entrenamiento', linewidth=2)
    plt.plot(red.historial_validacion, label='Validación', linewidth=2)
    plt.xlabel('Época')
    plt.ylabel('Pérdida (MSE)')
    plt.title('Evolución de la Pérdida - Levenberg-Marquardt')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    y_pred_train = red.predecir(X_train)
    plt.scatter(y_train, y_pred_train, alpha=0.6, s=20)
    plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
    plt.xlabel('Valor Real')
    plt.ylabel('Predicción')
    plt.title('Predicciones vs Valores Reales (Entrenamiento)')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('red_neuronal_regresion.png', dpi=150, bbox_inches='tight')
    print("\n✓ Gráfico guardado como 'red_neuronal_regresion.png'")
    plt.show()


if __name__ == "__main__":
    ejemplo_regresion()
