import numpy as np
from sympy import symbols, diff
import math
import csv
from invert_vof import invert_csv
from AItest import execAI

def get_params():
    # return [a, b, cx, cy]
    return [a, b, cx, cy]


def fun_limit_y(x, bottom_y, y_cell, dx, dy):
    return funx(x, y_cell, dx, dy) - bottom_y


def funx(x, y_cell, dx, dy):
    arr = get_params()
    return func_ellipse(x, arr[0], arr[1], arr[2], arr[3], y_cell, dx, dy)


def funy(y, x_cell, dx, dy):
    arr = get_params()
    return func_ellipse(y, arr[1], arr[0], arr[3], arr[2], x_cell, dx, dy)


def check_in(x, y, dx, dy):
    arr = get_params()
    return inside_ellipse(x, y, arr[0], arr[1], arr[2], arr[3], dx, dy)


def func_ellipse(x, a, b, cx, cy, y_cell, dx, dy):
    root = 1 - ((x - cx) ** 2) / (a ** 2)

    if root < -1e-9:  # genuinely outside, not a rounding artifact
        return float("inf")

    root = max(0.0, root)  # clamp away any tiny negatives at the boundary
    y = cy + (b * math.sqrt(root))
    if abs(y - y_cell) > dy:
        return y - 2 * (y - cy)
    return y


def inside_ellipse(x, y, a, b, cx, cy, dx, dy):
    part_x = (((x - cx) / a) ** 2)
    part_y = (((y - cy) / b) ** 2)
    if part_x + part_y <= 1 + 1e-12:
        return True
    else:
        return False



def simpson(func, a, b, bottom_y, y_cell, dx, dy):
    h = ((b - a) / 6)
    x = h * (func(a, bottom_y, y_cell, dx, dy) + (4 * func((a + b) / 2, bottom_y, y_cell, dx, dy)) + func(b, bottom_y,
                                                                                                          y_cell, dx,
                                                                                                          dy))
    return x


def calc_area(function, ini_x, final_x, orientation, inner, bottom_y, y_cell, area_rectangle, dx, dy):
    #     ---------------------
    #     |################### | <- orientation = upper
    #     |###############     |
    #     |##########          |
    #     |#####               |
    #     |##                  |
    #     ---------------------
    #
    #     ---------------------
    #     |         ##########| <- orientation = lower
    #     |       ############|
    #     |      #############|
    #     |   ################|
    #     |###################|
    #      --------------------
    if orientation == 'L':
        result = abs(simpson(function, ini_x, final_x, bottom_y, y_cell, dx, dy))
    elif orientation == 'U':
        result = abs(simpson(function, ini_x, final_x, (bottom_y + dy), y_cell, dx, dy))
    else:
        result = 0

    result_norm = abs((result + area_rectangle) / (dx * dy))
    if inner:
        return result_norm
    else:
        return 1 - result_norm


'''
def clasificacao (arr, iElem, jElem):
    maxI, maxJ = arr.shape
    iStart = max(0, iElem - 1)
    iEnd = min(maxI, jElem + 2)
    jStart = max(0, jElem - 1)
    jEnd = min(maxJ, jElem + 2)
    corte = arr[iStart:iEnd, jStart:jEnd]

    if arr[iElem][jElem] == 0 :
        for i in np.nditer(corte):
            if i != 0 :
                return 'I'
        return 'V'
    if  arr[iElem][jElem] == 1 :
        for i in np.nditer(corte):
            if i != 0:
                return 'I'
        return 'V'
    else:
        return 'I'
'''


def vof(x, y, dx, dy):
    #
    #     v1-----------------v2 <- upper_x
    #     |                   |
    #     |                   |
    #  dy |       (x,y)       |
    #     |                   |
    #     |                   |
    #     v 3-----------------v4 <- bottom_y
    #     ^         dx        ^
    #     |                   |
    #     left_x              right_x
    #
    # v1 = (upper_y,left_x)
    # v2 = (upper_y,right_x)
    # v3 = (lower_y,left_x)
    # v4 = (lower_y,right_x)
    #

    lower_y = y - dy / 2
    upper_y = y + dy / 2
    left_x = x - dx / 2
    right_x = x + dx / 2

    v1_in = check_in(left_x, upper_y, dx, dy)
    v2_in = check_in(right_x, upper_y, dx, dy)
    v3_in = check_in(left_x, lower_y, dx, dy)
    v4_in = check_in(right_x, lower_y, dx, dy)

    sumB = v1_in + v2_in + v3_in + v4_in

    area_rectangle = 0

    if sumB == 0:
        #     ---------------------
        #     |                    |
        #     |                    |
        #     |                    |
        #     |                    |
        #     |                    |
        #      ---------------------
        return 0
    elif sumB == 4:
        #     ---------------------
        #     |####################|
        #     |####################|
        #     |####################|
        #     |####################|
        #     |####################|
        #      ---------------------
        return 1
    elif sumB == 2:
        if v1_in == v3_in == 1:
            #     -----------|---------
            #     |##########|         |
            #     |##########|         |
            #     |##########|         |
            #     |##########|         |
            #     |##########|         |
            #      ----------|----------

            # return (abs(simpson(fun_limit_y, funy(v1y, v1x), funy(v3y, v3x), bottom_y)) + (dy * (min(funy(v1y, v1x),funy(v3y,v3x)) - v1x)))/(dx * dy)
            ini_x = funy(upper_y, x, dx, dy)
            final_x = funy(lower_y, x, dx, dy)
            area_rectangle = (min(ini_x, final_x) - left_x) * dy
            if min(ini_x, final_x) == final_x:
                orientation = 'L'
            else:
                orientation = 'U'
            inner = True

        elif v1_in == v3_in == 0:
            #     -----------|---------
            #     |          |#########|
            #     |          |#########|
            #     |          |#########|
            #     |          |#########|
            #     |          |#########|
            #      ----------|----------

            # return 1 - ((abs(simpson(fun_limit_y, funy(v1y, v1x), funy(v3y, v3x), bottom_y)) + (dy * (min(funy(v1y, v1x),funy(v3y,v3x)) - v1x)))/(dx * dy))
            ini_x = funy(upper_y, x, dx, dy)
            final_x = funy(lower_y, x, dx, dy)
            area_rectangle = (right_x - max(ini_x, final_x)) * dy
            if min(ini_x, final_x) == final_x:
                orientation = 'U'
            else:
                orientation = 'L'
            inner = True
        elif v4_in == v3_in == 1:
            #     ---------------------
            #     |                    |
            #     |                    |
            #     ----------------------
            #     |####################|
            #     |####################|
            #      ---------------------

            # return (abs(simpson(fun_limit_y, v1x, v2x, bottom_y)))/(dx * dy)
            ini_x = left_x
            final_x = right_x
            orientation = 'L'
            # unecessary for this case
            inner = True
        else:
            #     ---------------------
            #     |####################|
            #     |####################|
            #     ----------------------
            #     |                    |
            #     |                    |
            #      ---------------------
            # return 1 - (abs(simpson(fun_limit_y, v1x, v2x, bottom_y))) / (dx * dy)
            ini_x = left_x
            final_x = right_x
            orientation = 'U'
            # unecessary for this case
            inner = True

    elif sumB == 1:

        if (v1_in != v2_in) and (v1_in != v3_in) and (v1_in != v4_in):
            #     ----------|----------
            #     |#########/          |
            #     ----------           |
            #     |                    |
            #     |                    |
            #     |                    |
            #      ---------------------
            # return 1 - (((abs(simpson(fun_limit_y, v1x, funy(v1y, v1x), bottom_y))) + (dy * (dx - (funy(v1y, v1x) - x)))) /(dx * dy))
            ini_x = left_x
            final_x = funy(upper_y, x, dx, dy)
            orientation = 'U'
            inner = True

        elif (v2_in != v4_in) and (v2_in != v1_in) and (v2_in != v3_in):
            #     ----------|-----------
            #     |         \##########|
            #     |          -----------
            #     |                    |
            #     |                    |
            #     |                    |
            #      ---------------------
            # return 1 - (((abs(simpson(fun_limit_y, v2x, funy(v2y, v2y), bottom_y))) + (dy * (funy(v1y, v1x) - x))) /(dx * dy))
            ini_x = funy(upper_y, x, dx, dy)
            final_x = right_x
            orientation = 'U'
            inner = True

        elif (v3_in != v4_in) and (v3_in != v1_in) and (v3_in != v2_in):
            #     ---------------------
            #     |                    |
            #     |                    |
            #     |                    |
            #     -----------          |
            #     |##########\         |
            #      ----------|---------
            # return (abs(simpson(fun_limit_y, v3x, funy(v3y, v3x), bottom_y)))/(dx * dy)
            ini_x = left_x
            final_x = funy(lower_y, x, dx, dy)
            orientation = 'L'
            inner = True

        else:
            #     ---------------------
            #     |                    |
            #     |                    |
            #     |                    |
            #     |           ----------
            #     |          /#########|
            #      ----------|----------
            # return (abs(simpson(fun_limit_y, v4x, funy(v4y, v4x), bottom_y)))/(dx * dy)
            ini_x = funy(lower_y, x, dx, dy)
            final_x = right_x
            orientation = 'L'
            inner = True
    elif sumB == 3:

        if (v1_in != v2_in) and (v1_in != v3_in) and (v1_in != v4_in):
            #     ----------|----------
            #     |         /##########|
            #     ----------###########|
            #     |####################|
            #     |####################|
            #     |####################|
            #      ---------------------
            # return ((abs(simpson(fun_limit_y, v1x, funy(v1y, v1x), bottom_y))) + (dy * (dx - (funy(v1y, v1x) - x)))) /(dx * dy)
            ini_x = left_x
            final_x = funy(upper_y, x, dx, dy)
            orientation = 'U'
            inner = False


        elif (v2_in != v4_in) and (v2_in != v1_in) and (v2_in != v3_in):
            #     ----------|-----------
            #     |#########\          |
            #     |##########-----------
            #     |####################|
            #     |####################|
            #     |####################|
            #      ---------------------
            # return ((abs(simpson(fun_limit_y, v2x, funy(v2y, v2x), bottom_y))) + (dy * (funy(v1y, v1x) - x))) /(dx * dy)
            ini_x = funy(upper_y, x, dx, dy)
            final_x = right_x
            orientation = 'U'
            inner = False

        elif (v3_in != v4_in) and (v3_in != v1_in) and (v3_in != v2_in):
            #     ---------------------
            #     |####################|
            #     |####################|
            #     |####################|
            #     -----------##########|
            #     |          \#########|
            #      ----------|---------
            # return 1 - ((abs(simpson(fun_limit_y, v3x, funy(v3y, v3x), bottom_y))) / (dx * dy))
            ini_x = left_x
            final_x = funy(lower_y, x, dx, dy)
            orientation = 'L'
            inner = False

        else:
            #     ---------------------
            #     |####################|
            #     |####################|
            #     |####################|
            #     |###########----------
            #     |##########/         |
            #      ----------|----------
            #  return 1 - ((abs(simpson(fun_limit_y, v4x, funy(v4y, v4x), bottom_y))) / (dx * dy))
            ini_x = funy(lower_y, x, dx, dy)
            final_x = right_x
            orientation = 'L'
            inner = False
    else:
        return -1

    return calc_area(fun_limit_y, ini_x, final_x, orientation, inner, lower_y, y, area_rectangle, dx, dy)


def classificacao(matrix, method):
    n_y, n_x = matrix.shape

    matrix_classificacao = np.empty((n_y, n_x), dtype='<U1')

    for i in range(n_y):
        for j in range(n_x):
            valor = matrix[i][j]

            if 0 < valor < 1:
                matrix_classificacao[i][j] = 'I'

            elif valor == 1:

                if i > 0 and matrix[i - 1][j] == 0:
                    matrix_classificacao[i][j] = 'I'

                elif i < n_y - 1 and matrix[i + 1][j] == 0:
                    matrix_classificacao[i][j] = 'I'

                elif j > 0 and matrix[i][j - 1] == 0:
                    matrix_classificacao[i][j] = 'I'

                elif j < n_x - 1 and matrix[i][j + 1] == 0:
                    matrix_classificacao[i][j] = 'I'

                else:
                    matrix_classificacao[i][j] = 'F'

            else:
                matrix_classificacao[i][j] = 'V'

    return matrix_classificacao


def normal(x_cell, y_cell, i, j, classificacao):
    x, y = symbols('x, y', real=True)
    params = get_params()
    f = (x - params[2]) ** 2 / params[0] ** 2 + (y - params[3]) ** 2 / params[1] ** 2 - 1
    pdfx = diff(f, x)
    pdfy = diff(f, y)
    if classificacao[i, j] == 'I':
        size_vec = math.sqrt(pdfx.subs({x: x_cell, y: y_cell}) ** 2 + pdfy.subs({x: x_cell, y: y_cell}) ** 2)
        return pdfx.subs({x: x_cell, y: y_cell}) / size_vec, pdfy.subs({x: x_cell, y: y_cell}) / size_vec
    else:
        return 0, 0


def curvature(x_cell, y_cell, i, j, classificacao, normals):
    x = symbols('x')
    y = symbols('y')
    params = get_params()
    f_x = params[3] + params[1] * (1 - ((x - params[2]) ** 2) / params[0] ** 2) ** (0.5)
    f_y = params[2] + params[0] * (1 - ((y - params[3]) ** 2) / params[1] ** 2) ** (0.5)
    df_dx = diff(f_x, x)
    df_dy = diff(f_y, y)
    ddf_ddx = diff(df_dx, x)
    ddf_ddy = diff(df_dy, y)

    if classificacao[i, j] == 'I':
        if normals[i, j][0] < normals[i, j][1]:
            return (abs(ddf_ddx.subs({x: x_cell}))) / ((1 + (df_dx.subs({x: x_cell}) ** 2)) ** (3 / 2))
        else:
            return (abs(ddf_ddy.subs({y: y_cell}))) / ((1 + (df_dy.subs({y: y_cell}) ** 2)) ** (3 / 2))

    else:
        return 0

"""
def salvar_vtk_celula(
        caminho_arquivo: str,
        campo_cell_type: np.ndarray,
        campo_escalar: np.ndarray,
        campo_vetorial: np.ndarray,
        campo_curvature: np.ndarray,
        nx: int,
        ny: int,
        dx: float,
        dy: float,
        cx: float,
        cy: float,
        nome_campo: str = "campo_escalar",
        nome_vetorial: str = "Normals"
):
    Salva um campo escalar 2D associado às células de uma malha estruturada
    regular em um arquivo de formato VTK (legacy ASCII).

    Args:
        caminho_arquivo (str): O caminho completo para o arquivo de saída (ex: 'dados.vtk').
        campo_escalar (np.ndarray): Matriz 2D com os valores do campo escalar.
                                    A dimensão deve ser (ny, nx).
        nx (int): Número de pontos na direção x.
        ny (int): Número de pontos na direção y.
        dx (float): Espaçamento entre os pontos na direção x.
        dy (float): Espaçamento entre os pontos na direção y.
        cx (float): Coordenada x da origem da malha (canto inferior esquerdo).
        cy (float): Coordenada y da origem da malha (canto inferior esquerdo).
        nome_campo (str, optional): Nome do campo escalar a ser salvo no arquivo VTK.
                                    Padrão é "campo_escalar".
    # Validação das dimensões do campo escalar
    num_celulas_y, num_celulas_x = campo_escalar.shape
    if num_celulas_x != nx or num_celulas_y != ny:
        raise ValueError(
            f"A dimensão do campo escalar ({num_celulas_y}, {num_celulas_x}) "
            f"não é compatível com o número de células ({ny}, {nx})."
        )

    num_celulas = nx * ny

    try:
        with open(caminho_arquivo, 'w') as f:
            # --- 1. Cabeçalho VTK ---
            f.write("# vtk DataFile Version 3.0\n")
            f.write(f"Malha 2D Estruturada - {nome_campo}\n")
            f.write("ASCII\n")
            f.write("DATASET STRUCTURED_POINTS\n")

            # --- 2. Informação Geométrica/Topológica ---
            # Dimensões (número de PONTOS)
            f.write(f"DIMENSIONS {nx} {ny} 1\n")
            # Origem da malha (coordenada do primeiro ponto)
            f.write(f"ORIGIN {cx} {cy} 0.0\n")
            # Espaçamento entre os pontos
            f.write(f"SPACING {dx} {dy} 1.0\n")

            # --- 3. Dados das Células ---
            f.write(f"\nPOINT_DATA {num_celulas}\n")
            # Definição do campo escalar
            f.write(f"SCALARS {nome_campo} float 1\n")
            f.write("LOOKUP_TABLE default\n")

            # --- 4. Escrita dos dados ---
            # O VTK espera que os dados sejam escritos com o índice x variando mais
            # rapidamente. O método flatten() do numpy com a ordem 'C' (padrão)
            # faz exatamente isso.
            campo_achatado = campo_escalar.flatten(order='C')
            for valor in campo_achatado:
                f.write(f"{valor}\n")

            f.write(f"\nVECTORS {nome_vetorial} float\n")
            campo_vec_flat = campo_vetorial.flatten(order='C')  # (nx*ny, 2)
            for valor in campo_vec_flat:
                f.write(f"{valor[0]} {valor[1]} 0.0\n")

            # --- Escrita dos dados ---
            f.write(f"SCALARS cell_type int 1\n")
            f.write("LOOKUP_TABLE default\n")
            cell_type = campo_cell_type.flatten(order='C')
            for valor in cell_type:
                if (valor == 'I'):
                    f.write(f"2\n")
                elif (valor == 'F'):
                    f.write(f"1\n")
                elif (valor == 'V'):
                    f.write(f"0\n")
                else:
                    print("Error save vtk\n")

            f.write(f"SCALARS curvature float 1\n")
            f.write("LOOKUP_TABLE default\n")
            campo_achatado = campo_curvature.flatten(order='C')
            for valor in campo_achatado:
                f.write(f"{valor}\n")

        print(f"Arquivo '{caminho_arquivo}' salvo com sucesso!")

    except IOError as e:
        print(f"Erro ao escrever o arquivo '{caminho_arquivo}': {e}")

"""

def salvar_vtk_celula(
        caminho_arquivo: str,
        campo_cell_type: np.ndarray,
        campo_vof: np.ndarray,
        campo_normais: np.ndarray,
        campo_curvature: np.ndarray,
        nx: int,
        ny: int,
        dx: float,
        dy: float,
        cx: float,
        cy: float):

    num_cells = nx * ny

    with open(caminho_arquivo, "w") as f:

        # Header
        f.write("# vtk DataFile Version 3.0\n")
        f.write("VOF ellipse debug\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_GRID\n")

        # Structured grid dimensions (POINTS)
        f.write(f"DIMENSIONS {nx+1} {ny+1} 1\n")

        # Write grid points
        f.write(f"POINTS {(nx+1)*(ny+1)} float\n")

        for j in range(ny+1):
            for i in range(nx+1):
                x = cx + i*dx
                y = cy + j*dy
                f.write(f"{x} {y} 0.0\n")

        # Cell data
        f.write(f"\nCELL_DATA {num_cells}\n")

        # -------------------------
        # VOF scalar
        # -------------------------
        f.write("SCALARS VOF float 1\n")
        f.write("LOOKUP_TABLE default\n")

        for val in campo_vof.flatten(order='C'):
            f.write(f"{val}\n")

        # -------------------------
        # Cell type (I/F/V)
        # -------------------------
        f.write("\nSCALARS CellType int 1\n")
        f.write("LOOKUP_TABLE default\n")

        for val in campo_cell_type.flatten(order='C'):
            if val == 'I':
                f.write("2\n")
            elif val == 'F':
                f.write("1\n")
            else:
                f.write("0\n")

        # -------------------------
        # Normals
        # -------------------------
        f.write("\nVECTORS Normals float\n")

        flat_normals = campo_normais.flatten(order='C')
        for n in flat_normals:
            if isinstance(n, tuple):
                f.write(f"{n[0]} {n[1]} 0.0\n")
            else:
                f.write("0.0 0.0 0.0\n")

        # -------------------------
        # Curvature
        # -------------------------
        f.write("\nSCALARS Curvature float 1\n")
        f.write("LOOKUP_TABLE default\n")

        for val in campo_curvature.flatten(order='C'):
            f.write(f"{val}\n")

    print(f"{caminho_arquivo} saved.")


def save_csv(vof, normals, kappa, i, j, n_x, n_y, writer):
    data_row = ['-1', '-1', '-1', '-1', '-1', '-1', '-1', '-1', '-1', '-1', '-1', '-1']
    if i != 0:
        if j != 0:
            data_row[0] = vof[i - 1, j - 1]
        data_row[1] = vof[i - 1, j]
        if j != n_x - 1:
            data_row[2] = vof[i - 1, j + 1]

    if i != n_y - 1:
        if j != 0:
            data_row[6] = vof[i + 1, j - 1]
        data_row[7] = vof[i + 1, j]
        if j != n_x - 1:
            data_row[8] = vof[i + 1, j + 1]

    if j != 0:
        data_row[3] = vof[i, j - 1]

    data_row[4] = vof[i, j]

    if j != n_x - 1:
        data_row[5] = vof[i, j + 1]

    data_row[9] = normals[i, j][0]
    data_row[10] = normals[i, j][1]
    data_row[11] = kappa[i, j]

    writer.writerow(data_row)




def inicio(writer, writerval):
    # X and Y values for each cell
    #     |-------------------|
    #     |                   |
    # dy  |                   |
    #     |                   |
    #     |                   |
    #     |-------------------|
    #               dx
    dx = 0.1
    dy = 0.1
    n_x = math.ceil(2 * a/dx) + 10
    n_y = math.ceil(2 * b/dy) + 10
    off_center_x = 0
    off_center_y = 0
    matrix = np.zeros((n_y, n_x))
    normals = np.empty((n_y, n_x), dtype='object')
    kappa = np.zeros((n_y, n_x))  # curvature

    for i in range(n_y):
        for j in range(n_x):
            x_center_of_cell = ((dx * j) + dx / 2) + off_center_x
            y_center_of_cell = ((dy * i) + dy / 2) + off_center_y
            matrix[i, j] = vof(x_center_of_cell, y_center_of_cell, dx, dy)

    #print(matrix)
    #print(np.shape(matrix))

    classificacao_matrix = classificacao(matrix, 'matrix')

    for i in range(n_y):
        for j in range(n_x):
            x_center_of_cell = ((dx * j) + dx / 2) + off_center_x
            y_center_of_cell = ((dy * i) + dy / 2) + off_center_y
            normals[i, j] = normal(x_center_of_cell, y_center_of_cell, i, j, classificacao_matrix)

    #print(classificacao_matrix)
    #print(normals)


#    for i in range(n_y):
#        for j in range(n_x):
#            x_center_of_cell = ((dx * j) + dx / 2) + off_center_x
#            y_center_of_cell = ((dy * i) + dy / 2) + off_center_y
#            if classificacao_matrix[i, j] == 'I':
#                kappa[i, j] = curvature(x_center_of_cell, y_center_of_cell, i, j, classificacao_matrix, normals)
#            else:
#                kappa[i, j] = 0.0


    #print(kappa)
    k = 0
    for i in range(n_y):
        for j in range(n_x):
            if classificacao_matrix[i, j] == 'I':
                if k%5 == 0:
                    save_csv(matrix, normals, kappa, i, j, n_x, n_y, writerval)
                else:
                    save_csv(matrix, normals, kappa, i, j, n_x, n_y, writer)
            k += 1
    if np.isinf(matrix).any() or (a == 0.5 and b == 0.5):
        print("found")
        matrix[np.isinf(matrix)] = -999
        salvar_vtk_celula(
            "debug_output.vtk",
            classificacao_matrix,
            matrix,
            normals,
            kappa,
            n_x,
            n_y,
            dx,
            dy,
            off_center_x,
            off_center_y
        )



if __name__ == '__main__':
    file = open("data.csv", "a", newline="")
    cswriter = csv.writer(file)
    validation = open("validation.csv", "a", newline="")
    csvalwriter = csv.writer(validation)

    # cswriter.writerow([
    #     "v00", "v01", "v02",
    #     "v10", "v11", "v12",
    #     "v20", "v21", "v22",
    #     "normalx", "normaly", "kappa"
    # ])

    # csvalwriter.writerow([
    #     "v00", "v01", "v02",
    #     "v10", "v11", "v12",
    #     "v20", "v21", "v22",
    #     "normalx", "normaly", "kappa"
    # ])


#    for a, b in (
#            [(0.3, 0.3), (0.5, 0.5), (1, 1), (2, 2), (3, 3), (5, 5), (7, 7), (10, 10), (15, 15), (20, 20), (30, 30), (50, 50), (70, 70), (100, 100),
#             (1, 2), (1, 5), (1, 8), (1, 10), (1, 15), (1, 20), (1, 25), (1, 30), (1, 40), (1, 50), (1, 70), (1, 100),
#             (2, 1), (5, 1), (8, 1), (10, 1), (15, 1), (20, 1), (25, 1), (30, 1), (40, 1), (50, 1), (70, 1), (100, 1),
#             (2,4), (2,10), (2,16), (2,20), (2,30), (2,40), (2,50), (2,60), (2,80), (2,100), (2,140), (2,200),
#             (4,2), (10,2), (16,2), (20,2), (30,2), (40,2), (50,2), (60,2), (80,2), (100,2), (140,2), (200,2),
#             (4,8), (4,20), (4,32), (4,40), (4,60), (4,80), (4,100), (4,120), (4,160), (4,200), (4,280), (4,400),
#             (8,4), (20,4), (32,4), (40,4), (60,4), (80,4), (100,4), (120,4), (160,4), (200,4), (280,4), (400,4),
#             (8,16), (8,40), (8,64), (8,80), (8,120), (8,160), (8,200), (8,240), (8,320), (8,400), (8,560), (8,800),
#             (16,8), (40,8), (64,8), (80,8), (120,8), (160,8), (200,8), (240,8), (320,8), (400,8), (560,8), (800,8)]):
#        cx = a + 0.5
#        cy = b + 0.5
#        inicio(cswriter, csvalwriter)
#        print(f"{a}-{b}")
#
#
#    for a, b in (
#            [(0.50,0.35), (0.35, 0.50), (0.50,0.40), (0.40, 0.50), (0.50,0.45), (0.45, 0.50), (0.50,0.55), (0.55, 0.50), (0.50,0.60), 
#             (0.60, 0.50), (0.50,0.65), (0.65, 0.50), (1.00,0.70), (0.70, 1.00), (1.00,0.80), (0.80, 1.00), (1.00,0.90), (0.90, 1.00), 
#             (1.00,1.10), (1.10, 1.00), (1.00,1.20), (1.20, 1.00), (1.00,1.30),(1.30, 1.00), (2.00,1.40), (1.40, 2.00), (2.00,1.60), 
#             (1.60, 2.00), (2.00,1.80), (1.80, 2.00), (2.00,2.20), (2.20, 2.00), (2.00,2.40), (2.40, 2.00), (2.00,2.60), (2.60, 2.00), 
#             (3.00,2.10), (2.10, 3.00), (3.00,2.40), (2.40, 3.00), (3.00,2.70), (2.70, 3.00), (3.00,3.30), (3.30, 3.00), (3.00,3.60), 
#             (3.60, 3.00), (3.00,3.90), (3.90, 3.00), (5.00,3.50), (3.50, 5.00), (5.00,4.00), (4.00, 5.00), (5.00,4.50), (4.50, 5.00), 
#             (5.00,5.50), (5.50, 5.00), (5.00,6.00), (6.00, 5.00), (5.00,6.50), (6.50, 5.00), (7.00,4.90), (4.90, 7.00), (7.00,5.60), 
#             (5.60, 7.00), (7.00,6.30), (6.30, 7.00), (7.00,7.70), (7.70, 7.00), (7.00,8.40), (8.40, 7.00), (7.00,9.10), (9.10, 7.00), 
#             (10.00,7.00), (7.00, 10.00), (10.00,8.00), (8.00, 10.00), (10.00,9.00), (9.00, 10.00), (10.00,11.00), (11.00, 10.00), 
#             (10.00,12.00), (12.00, 10.00), (10.00,13.00), (13.00, 10.00), (15.00,10.50), (10.50, 15.00), (15.00,12.00), (12.00, 15.00), 
#             (15.00,13.50), (13.50, 15.00), (15.00,16.50), (16.50, 15.00), (15.00,18.00), (18.00, 15.00), (15.00,19.50), (19.50, 15.00), 
#             (20.00,14.00), (14.00, 20.00), (20.00,16.00), (16.00, 20.00), (20.00,18.00), (18.00, 20.00), (20.00,22.00), (22.00, 20.00), 
#             (20.00,24.00), (24.00, 20.00), (20.00,26.00), (26.00, 20.00), (30.00,21.00), (21.00, 30.00), (30.00,24.00), (24.00, 30.00), 
#             (30.00,27.00), (27.00, 30.00), (30.00,33.00), (33.00, 30.00), (30.00,36.00), (36.00, 30.00), (30.00,39.00), (39.00, 30.00), 
#             (50.00,35.00), (35.00, 50.00), (50.00,40.00), (40.00, 50.00), (50.00,45.00), (45.00, 50.00), (50.00,55.00), (55.00, 50.00), 
#             (50.00,60.00), (60.00, 50.00), (50.00,65.00), (65.00, 50.00), (70.00,49.00), (49.00, 70.00), (70.00,56.00), (56.00, 70.00), 
#             (70.00,63.00), (63.00, 70.00), (70.00,77.00), (77.00, 70.00), (70.00,84.00), (84.00, 70.00), (70.00,91.00), (91.00, 70.00), 
#             (100.00,70.00), (70.00, 100.00), (100.00,80.00), (80.00, 100.00), (100.00,90.00), (90.00, 100.00), (100.00,110.00), 
#             (110.00, 100.00), (100.00,120.00), (120.00, 100.00), (100.00,130.00), (130.00, 100.00)]):
#        cx = a + 0.5
#        cy = b + 0.5
#        inicio(cswriter, csvalwriter)
#        print(f"{a}-{b}")

    extra = []
    for _ in range(100):
        a = 10**np.random.uniform(0, 2)   # 1 to 100
        #ratio = 10**np.random.uniform(-2, 2)  # 0.01 to 100
        #b = a * ratio
        b = 10**np.random.uniform(0, 2)   # 1 to 100
        extra.append((a, b))

    for a, b in extra :
        cx = a + 0.5
        cy = b + 0.5
        inicio(cswriter, csvalwriter)
        print(f"{a}-{b}")

    invert_csv("data.csv")
    invert_csv("validation.csv")

    execAI()

