#En primer lugar, importamos la biblioteca pandas para usar datos de Excel
import pandas as pd

#Importamos la librería numpy para hacer operaciones matemáticas con los datos
# de Excel
import numpy as np

#Cargamos el archivo "Global-mean monthly, seasonal, and annual means,
# 1880-present"
url = "https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv"
df = pd.read_csv(url, skiprows=1, sep=",")
df.columns = df.columns.str.strip()

#Para verificar que el archivo esta cargado correctamente mostraremos en la
# consola la primera fila:
print(df.head())
print(df.columns)

# Extraemos las columnas "Year" y "J-D"
df = df[["Year", "J-D"]]

#Cada dato que se encuentre como "***" dentro del Excel, lo vamos a convertir
# en NaN
df["J-D"] = pd.to_numeric(df["J-D"], errors="coerce")

#Eliminamos las filas con los datos inválidos (NaN)
df = df.dropna()

#Vamos a convertir los valores que extrajimos en variables (la variable
# independiente x será "Year" y la variable dependiente y será "J-D"),
# para trabajar en Numpy con ellos:
x_original = df["Year"].values
y = df["J-D"].values

#Vamos a transformar los años al intervalo [0,1] con el fin de provocar una
# inestabilidad numérica y evidenciar un colapso:
x_min = x_original.min()
x_max = x_original.max()

x = (x_original - x_min) / (x_max - x_min)

# Mostramos en la consola el resultado para verificar que los datos estén
# correctamente cargados:
print("\nRango original de x:", x_min, "a", x_max)
print("Rango escalado de x:", x.min(), "a", x.max())
print("Número de datos:", len(x))

#A continuación vamos a construir la matriz de Vandermonde A
#En primer lugar, definimos el grado del polinomio:
d = 12

#Guardamos los datos y definimos los números de filas con:
m = len(x)

#Creamos la matriz:
A = np.zeros((m, d + 1))

#LLenamos la matriz A con elementos:
for i in range(m):
    for j in range(d + 1):
        A[i, j] = x[i] ** j

#Verificamos si la creación de la matriz se realizó correctamente:
print("Dimensión de A:", A.shape)
print("Primeras filas de A:")
print(A[:5])

#Vamos a resolver ATAc = ATy
#Definimos las matrices:
ATA = A.T @ A
ATy = A.T @ y

#Resolvemos el sistema:
c = np.linalg.inv(ATA) @ ATy

#Mostramos el resultado en la consola:
print("\nCoeficientes del polinomio:")
print(c)

#Calculamos el número de condición:
cond_ATA = np.linalg.cond(ATA)

#Mosramos el número de condición en consola:
print("\nNúmero de Condición:")
print("Condición de A^T A:", cond_ATA)

#Implementamos la biblioteca para hacer gráficos:
import matplotlib.pyplot as plt

#Vamos a crear la curva de tendencia del polinomio con 500 valores
# entre los años mínimos y máximos:
x_plot_original = np.linspace(x_min, x_max, 500)

#Vamos a escalar ese dominio a [0,1]:
x_plot_scaled = (x_plot_original - x_min) / (x_max - x_min)

#Vamos a crear un vector de ceros del mismo tamaño que
# x_plot_scaled para construir el polinomio acumulando términos:
y_plot = np.zeros_like(x_plot_scaled)

for j in range(len(c)):
    y_plot += c[j] * (x_plot_scaled ** j)

#Creamos el espacio para la gráfica:
plt.figure()

#Agregamos los datos reales:
plt.scatter(x_original, y, label="Datos reales", s=10)

#Agregamos la tendencia del polinomio:
plt.plot(x_plot_original, y_plot, label="Polinomio (Ecuaciones Normales)")

#Agregamos títulos al gráfico:
plt.xlabel("Años")
plt.ylabel("Temperatura (°C)")
plt.title("Polinomio resultante sobre los datos originales")
plt.legend()

#Agregamos cuadrícula a la gráfica:
plt.grid()

#Mostramos la gráfica en consola:
plt.show()

#Creamos la función mgs_qr(A):
def mgs_qr(A):

  #Implementamos una librería estándar para realizar operaciones matemáticas:
    import math

    #Definimos el número de filas (datos):
    m = len(A)

    #Definimos el número de columnas (grado del polinomio + 1):
    n = len(A[0])

    #Vamos a guardar los vectores ortonormales en una variable llamada Q:
    Q = [[0.0 for _ in range(n)] for _ in range(m)]

    #Vamos a guardar los coeficientes en una variable llamada R:
    R = [[0.0 for _ in range(n)] for _ in range(n)]

    #Creamos V para modificar sus columnas y no las de A:
    V = [row[:] for row in A]

    #Hacemos producto punto de u⋅v:
    def dot(u, v):
        return sum(u[i] * v[i] for i in range(len(u)))

    #Hacemos la norma de v:
    def norm(v):
        return math.sqrt(dot(v, v))

    #Vamos a recorrer las columnas:
    for k in range(n):
        v_k = [V[i][k] for i in range(m)]

        #Calculamos la norma de v sub k:
        R[k][k] = norm(v_k)

        #Hacemos un condicional para evitar la división por 0:
        if R[k][k] == 0:
            continue

        for i in range(m):

          #Normalizamos v sub k para construir Q:
            Q[i][k] = v_k[i] / R[k][k]

        #Ortogonalizamos las demás columnas:
        for j in range(k + 1, n):
            v_j = [V[i][j] for i in range(m)]

            #Hacemos una proyección de v sub j sobre q sub k:
            R[k][j] = dot([Q[i][k] for i in range(m)], v_j)

            for i in range(m):

              #Para que los vectores queden ortogonales se quita la parte de v
              # sub j que apunta en dirección q sub k:
                V[i][j] -= R[k][j] * Q[i][k]

    #Mostramos en la consola la dimensión de Q y R:
    print("Dimensión Q:", len(Q), "x", len(Q[0]))
    print("Dimensión R:", len(R), "x", len(R[0]))

    return Q, R

#Llamamos la función que acabamos de realizar:
Q_mgs, R_mgs = mgs_qr(A)

#Creamos la función householder_qr(A):
def householder_qr(A):

  #Implementamos una librería estándar para realizar operaciones matemáticas:
    import math

    #Definimos el número de filas (datos):
    m = len(A)

    #Definimos el número de columnas (grado del polinomio + 1):
    n = len(A[0])

    #Usaremos una copia de A llamada R, la cuál se convertirá en la matriz
    # triangular:
    R = [row[:] for row in A]

    #Construimos una matriz identidad m x m:
    Q = [[float(i == j) for j in range(m)] for i in range(m)]

    #Hacemos produto punto de u⋅v:
    def dot(u, v):
        return sum(u[i] * v[i] for i in range(len(u)))

    #Hacemos la norma de v:
    def norm(v):
        return math.sqrt(dot(v, v))

    #Recorremos las columnas:
    for k in range(n):

        #Tomamos la columna k desde la fila k hacia abajo:
        x = [R[i][k] for i in range(k, m)]

        #El tamaño del vector será:
        norm_x = norm(x)

        if norm_x == 0:
            continue

        #Para evitar la cancelación catastrófica elegimos el signo de α:
        alpha = -norm_x if x[0] >= 0 else norm_x

        #Creamos un vector base canónico llamado e1:
        e1 = [0.0] * len(x)
        e1[0] = 1.0

        #Construimos el vector reflector:
        v = [x[i] - alpha * e1[i] for i in range(len(x))]

        #Normalizamos el vector reflector:
        v_norm = norm(v)
        if v_norm == 0:
            continue

        v = [vi / v_norm for vi in v]

        #Construimos la matriz de reflexión:
        H = [[float(i == j) for j in range(m)] for i in range(m)]

        for i in range(k, m):
            for j in range(k, m):
                H[i][j] -= 2 * v[i-k] * v[j-k]

        #Actualizamos R con H (R = H * R):
        R = [[sum(H[i][l] * R[l][j] for l in range(m)) for j in range(n)] for i in range(m)]

        #Actualizamos Q al acumular las transformaciones (Q = Q * H^T):
        Q = [[sum(Q[i][l] * H[l][j] for l in range(m)) for j in range(m)] for i in range(m)]

    #Mostramos en la consola la dimensión de Q y R:
    print("Dimensión Q:", len(Q), "x", len(Q[0]))
    print("Dimensión R:", len(R), "x", len(R[0]))

    #Adicionalmente mostramos las primeras filas de R para verificar que es
    # triangular:
    print("\nPrimeras filas de R (debe ser triangular):")
    for fila in R[:5]:
      print([round(float(x), 5) for x in fila[:5]])

    return Q, R

#Llamamos la función que acabamos de realizar:
Q_h, R_h = householder_qr(A)

#Importamos la función scipy para resolver sistemas triangulares:
from scipy.linalg import solve_triangular

#Definimos una función para calcular QTy:
def QT_por_y(Q, y):

  #Agregamos el tamaño de la matriz Q:
    m = len(Q)

    #Se crea un vector para guardar el resultado QTy:
    resultado = [0.0]*m

    #Hacemos un condicional para realizar producto punto entre las fila de QT
    # y y:
    for i in range(m):
        for j in range(m):
            resultado[i] += Q[j][i] * y[j]

    #Devuelve el vector con QTy, llamado b:
    return resultado

#Ejecutamos b, es decir, QTy:
b = QT_por_y(Q_h, y)

#Número de columnas de R (n = 13):
n = len(R_h[0])

#Tomamos la submatriz superior de R (n x n)
R_reducida = [fila[:n] for fila in R_h[:n]]

#Tomamos los primeros 13 valores de b para que coincida con R:
b_reducido = b[:n]

#Resolvemos el sistema Rc = b:
c_house = solve_triangular(R_reducida, b_reducido)

#Mostramos los resultados:
print("\nCoeficientes del polinomio:")
print("\n")
for val in c_house:
  print(val)

import matplotlib.pyplot as plt

#Hacemos una función que toma el polinomio y te dice cuánto vale para cada x.
def evaluar_polinomio(c, x_vals):

  #Hacemos una lista donde se gusrdarán los resultados
    y_vals = []

    #Vamos a recorrer cada valor de x con un condicional:
    for xi in x_vals:
        suma = 0.0
        pot = 1.0   # evita recalcular potencias grandes
        for cj in c:

          #Creamos el resultado del polinomio con respecto a la suma:
            suma += cj * pot

            #Creamos la potencia actual de x que se va actualizando
            pot *= xi

        #Guarda el resultado de la suma:
        y_vals.append(suma)

    #Hacemos que se devuelvan todos los valores del polinomio:
    return y_vals


#Vamos a generar 500 puntos entre 0 y 1:
x_suave = [i/500 for i in range(500)]

#Calculamos el valor del polinomio en cada punto:
y_suave = evaluar_polinomio(c_house, x_suave)

#Convertimos a años reales:
x_suave_original = [x_min + xi*(x_max - x_min) for xi in x_suave]


#Creamos el espacio de la gráfica:
plt.figure(figsize=(10,6))

#Añadimos los Datos Reales:
plt.scatter(x_original, y, label="Datos reales")

#Añadimos el ajuste QR:
plt.plot(x_suave_original, y_suave, color="red", label="Ajuste QR (Householder)")


#Limitamos el eje Y del modelo:
plt.ylim(min(y)-0.5, max(y)+0.5)

#Nombramos las etiquetas en la gráfica:
plt.xlabel("Años")
plt.ylabel("Temperatura (°C)")
plt.title("Gráfica del nuevo polinomio sobre los datos originales")
plt.legend()

#Agregamos cuadrícula a la gráfica:
plt.grid()

#Mostramos la gráfica en la consola:
plt.show()

#Importamos la librería math para habilitar funciones matemáticas:
import math

#Hacemos la transpuesta de A, es decir, cambiamos sus filas por sus columnas:
def transpuesta(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]

#Multiplicamos la matriz A⋅B y se obtendrá la matriz C:
def multiplicar(A, B):
    m = len(A)
    n = len(B[0])
    p = len(B)

    C = [[0.0 for _ in range(n)] for _ in range(m)]

    #Usamos un condicional paara multiplicar la componente de cada matriz:
    for i in range(m):
        for j in range(n):
            for k in range(p):
                C[i][j] += A[i][k] * B[k][j]

    return C

#Creamos la matriz identidad de tamaño n x n:
def identidad(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

#Creamos una función para calcular la norma de Frobenius:
def norma_frobenius(A):
    suma = 0.0
    for i in range(len(A)):
        for j in range(len(A[0])):
            suma += A[i][j]**2
    return math.sqrt(suma)

#Hallamos la transpuesta de Q:
QT = transpuesta(Q_mgs)

#Multiplicamos Q transpuesta por Q:
QTQ = multiplicar(QT, Q_mgs)

#Creamos una matriz identidad del mismo tamaño de Q:
I = identidad(len(QTQ))

#Calculamos QTQ−I:
error_mgs = [[QTQ[i][j] - I[i][j] for j in range(len(I))] for i in range(len(I))]

#Hallamos la norma de Frobenius de QTQ−I:
norma_mgs = norma_frobenius(error_mgs)

#Mostramos en pantalla el resultado:
print("||Q^T Q - I|| (MGS):", norma_mgs)

#Hallamos la transpuesta de Q:
QT = transpuesta(Q_h)

#Multiplicamos Q transpuesta por Q:
QTQ = multiplicar(QT, Q_h)

#Creamos una matriz identidad del mismo tamaño de Q:
I = identidad(len(QTQ))

#Calculamos QTQ−I:
error_house = [[QTQ[i][j] - I[i][j] for j in range(len(I))] for i in range(len(I))]

#Hallamos la norma de Frobenius de QTQ−I:
norma_house = norma_frobenius(error_house)

#Mostramos en pantalla el resultado:
print("||Q^T Q - I|| (Householder):", norma_house)

