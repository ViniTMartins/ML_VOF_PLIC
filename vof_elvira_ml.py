#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vof_elvira.py
=============

Método VOF (Volume-of-Fluid) com reconstrução PLIC pelo esquema ELVIRA e
advecção geométrica direcional (operator split), em malha MAC (deslocada).

Casos-teste
-----------
1. Disco fendido de Zalesak (rotação de corpo rígido, uma volta completa)
   - domínio [0,1]^2, disco de raio R = 0.15 centrado em (0.5, 0.75),
     fenda de largura 0.05 e altura 0.25 (de y = 0.60 a y = 0.85).
2. Deformação de um elemento circular: "single vortex" (Rider & Kothe, 1998)
   - círculo de raio R = 0.15 centrado em (0.5, 0.75);
   - campo de velocidade com inversão temporal cos(pi t / T), T = 8
     (em t = T/2 a deformação é máxima; em t = T o círculo deve voltar
     à forma inicial).

Nos dois casos a solução exata em t = T coincide com a condição inicial,
de modo que os erros são calculados diretamente contra o estado inicial:
  - erro de volume, célula a célula: normas L1, L2 e Linf de f(T) - f(0);
  - erro geométrico (posição da interface): distância entre os segmentos
    PLIC e a interface exata, medida nos dois sentidos (E1, E2 e Einf =
    distância de Hausdorff), ver seção 4b.

Algoritmo (um passo de tempo)
-----------------------------
  1. Avalia a velocidade nas faces da malha MAC no instante t^{n+1/2}
     (u nas faces verticais, v nas faces horizontais), obtida de uma
     função corrente discreta => divergente discreto nulo em cada célula.
  2. Escolhe a ordem das varreduras: x-y nos passos pares e y-x nos passos
     ímpares (alternância de Strang, como em Puckett et al., 1997).
  3. Para cada varredura (direção d = x ou y):
       a. Reconstrói a interface (PLIC) em cada célula mista com o ELVIRA
          (Pilliod & Puckett, 2004), a partir do campo f corrente.
       b. Calcula, em cada face normal a d, o volume de fluido que atravessa
          a face em dt: é o volume de fluido (dado pela reta PLIC) contido
          no retângulo de largura |u_face| dt adjacente à face, dentro da
          célula doadora (upwind).  => fluxo geométrico.
       c. Atualiza f com a forma conservativa + correção de divergente
          direcional (Puckett et al., 1997; Pilliod & Puckett, 2004).
          Sendo G os volumes fluxados (em fração do volume da célula),
          Du = (dt/dx)(u_{i+1/2} - u_{i-1/2}) e Dv = (dt/dy)(v_{j+1/2} - v_{j-1/2}):
            1a varredura (Euleriana implícita):
                f~      = (f^n - (G_{i+1/2} - G_{i-1/2})) / (1 - Du)
            2a varredura (Euleriana explícita, com o MESMO f~):
                f^{n+1} = f~ - (G_{j+1/2} - G_{j-1/2}) + f~ Dv
          Somando sobre o domínio: sum f^{n+1} = sum f^n + sum f~ (Du + Dv),
          e como o divergente discreto é nulo (Du + Dv = 0), a massa é
          conservada à precisão de máquina. Em células cheias, f~ = f^{n+1} = 1.
          (Obs.: usar a forma explícita nas duas varreduras gera um erro de
          massa O(dt), que no single vortex chega a vários por cento.)
       d. Limita f ao intervalo [0, 1] (contabilizando o que foi cortado).
  4. Registra massa, e grava arquivos VTK nos instantes de saída.

Saídas (para o ParaView)
------------------------
  - f_XXXX.vtk         campo de fração de volume (legacy VTK, STRUCTURED_POINTS,
                       dados por célula: f e velocidade no centro da célula)
  - interface_XXXX.vtk segmentos PLIC da interface reconstruída (legacy VTK,
                       POLYDATA, com f e normal por segmento)
  - f.vtk.series,
    interface.vtk.series  séries temporais (JSON) que o ParaView >= 5.5 abre
                       diretamente, com os tempos físicos, para os .vtk legacy
  - f_XXXX.vti, interface_XXXX.vtp, f.pvd, interface.pvd
                       cópias em VTK XML + coleções .pvd (o formato .pvd só
                       indexa arquivos XML; use-as se preferir o .pvd)
  - interface_exata.vtk  contorno exato da forma inicial (= forma final exata)
  - massa.csv          histórico da massa e do erro relativo de massa
  - convergencia_<caso>.csv  (com --convergencia) erros em f (L1, L2, Linf),
                       erros geométricos E1, E2, Einf em t = T e só da
                       reconstrução (t = 0), com as ordens observadas
  - nos interface_XXXX.vtk, quando a interface exata é conhecida (Zalesak:
    sempre; vórtice: t = 0 e t = T), os campos dist_media e dist_max dão a
    distância de cada segmento PLIC à interface exata

Reconstrução por aprendizado de máquina (extensão)
--------------------------------------------------
Além do ELVIRA, este arquivo permite trocar a etapa 3a (cálculo da normal da
interface em cada célula mista) por uma rede neural treinada (PatchCNN ou
PatchMLP, mesmas definições do hexbin_correlation_report.py). A rede recebe o
bloco 3x3 de frações de volume e devolve a normal (nx, ny); a constante d da
reta continua sendo calculada por constante_reta, de modo que a reta PLIC
conserva EXATAMENTE o volume da célula, como no ELVIRA. Todo o resto (fluxos
geométricos, correção de divergente, limitação, métricas) é idêntico, então
as diferenças nos resultados vêm só da normal.

  --comparar  roda ELVIRA e o(s) modelo(s) ML no mesmo caso/malha e imprime
              uma tabela lado a lado com as MESMAS métricas (L1, L2, Linf de f,
              E1/E2/Einf geométricos em t = T, E1/E2/Einf só da reconstrução,
              erro de massa, CPU) + a razão ML/ELVIRA.

Convenção do bloco 3x3 e da normal: o código usa F[a, b] com a = deslocamento
em x e b = deslocamento em y, e normal apontando PARA FORA do fluido. Os dados
de treino podem ter outra convenção (ex.: linhas da imagem = y, normal para
dentro). Por isso, ao carregar cada modelo, o script CALIBRA a convenção: gera
retas aleatórias de normal conhecida, testa as 8 orientações do bloco x 8
transformações da normal e escolhe a de menor erro angular (veja --ml-calibrar
e --ml-transf para ver/forçar o resultado).

Uso
---
  python vof_elvira.py --caso zalesak --N 128
  python vof_elvira.py --caso vortice --N 128 --T 8
  python vof_elvira.py --caso ambos --convergencia --Ns 32 64 128 256 --saidas 40
  python vof_elvira.py --teste-elvira
  python vof_elvira_ml.py --caso zalesak --N 128 --comparar
  python vof_elvira_ml.py --caso ambos --comparar --convergencia --Ns 32 64 128
  python vof_elvira_ml.py --ml-calibrar --ml cnn mlp

Numba é opcional: se estiver instalado (pip install numba), os laços
críticos (ELVIRA, fluxos, atualização) são compilados; caso contrário o
código roda em Python puro (correto, mas bem mais lento).

Referências
-----------
  Puckett, Almgren, Bell, Marcus & Rider (1997), J. Comput. Phys. 130, 269-282.
  Pilliod & Puckett (2004), J. Comput. Phys. 199, 465-502.
  Zalesak (1979), J. Comput. Phys. 31, 335-362.
  Rider & Kothe (1998), J. Comput. Phys. 141, 112-152.
  Scardovelli & Zaleski (2000), J. Comput. Phys. 164, 228-237.
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import time

import numpy as np

# ---------------------------------------------------------------------------
# Numba opcional: se não estiver disponível, "njit" vira um decorador nulo.
# ---------------------------------------------------------------------------
try:
    from numba import njit
    USANDO_NUMBA = True
except ImportError:  # pragma: no cover
    USANDO_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def decorador(func):
            return func
        return decorador


# Tolerância para classificar células como vazias (f <= EPS) ou cheias
# (f >= 1 - EPS). Células com EPS < f < 1 - EPS são "mistas" (interfaciais).
EPS = 1.0e-10


# ===========================================================================
# 1. GEOMETRIA PLIC: relações volume <-> reta (Scardovelli & Zaleski, 2000)
# ===========================================================================
#
# Convenção usada em todo o código: em cada célula mista a interface é a reta
#       nx * x + ny * y = d        (coordenadas locais da célula)
# com a normal n = (nx, ny) unitária apontando PARA FORA do fluido; o fluido
# ocupa o semiplano  nx * x + ny * y <= d.  As coordenadas locais têm origem
# no canto inferior esquerdo da célula, que ocupa [0, dx] x [0, dy].

@njit(cache=True)
def area_frac(nx, ny, d, x0, y0, wx, wy):
    """Fração (0..1) do retângulo [x0, x0+wx] x [y0, y0+wy] ocupada pelo
    semiplano  nx*x + ny*y <= d.

    Passos:
      (i)   muda a origem para o canto (x0, y0) do retângulo;
      (ii)  escreve o semiplano em coordenadas normalizadas X, Y em [0,1]:
                c1 X + c2 Y <= a,  c1 = nx wx,  c2 = ny wy;
      (iii) se c1 < 0 (ou c2 < 0), reflete X -> 1 - X (ou Y -> 1 - Y), de
            modo que c1, c2 >= 0 (a área não muda com a reflexão);
      (iv)  normaliza por s = c1 + c2 e aplica a fórmula fechada de
            Scardovelli & Zaleski (2000) com m1 = min/s, m2 = max/s.
    """
    # (i) constante da reta relativa ao canto do retângulo
    a = d - nx * x0 - ny * y0
    # (ii) coeficientes no retângulo normalizado
    c1 = nx * wx
    c2 = ny * wy
    # (iii) reflexões para deixar os coeficientes não negativos
    if c1 < 0.0:
        a -= c1
        c1 = -c1
    if c2 < 0.0:
        a -= c2
        c2 = -c2
    s = c1 + c2
    if s <= 1.0e-300:                      # normal degenerada (não ocorre)
        return 1.0 if a >= 0.0 else 0.0
    # (iv) constante normalizada: al em [0, 1] cobre todos os casos de corte
    al = a / s
    if al <= 0.0:
        return 0.0
    if al >= 1.0:
        return 1.0
    m1 = min(c1, c2) / s
    m2 = 1.0 - m1                          # m2 >= 1/2
    if al < m1:                            # triângulo
        return al * al / (2.0 * m1 * m2)
    elif al <= m2:                         # trapézio
        return al / m2 - m1 / (2.0 * m2)
    else:                                  # célula menos um triângulo
        r = 1.0 - al
        return 1.0 - r * r / (2.0 * m1 * m2)


@njit(cache=True)
def constante_reta(nx, ny, f, wx, wy):
    """Problema inverso: dado a normal (nx, ny) e a fração f da célula
    [0, wx] x [0, wy], devolve d tal que area_frac(nx, ny, d, 0, 0, wx, wy) = f.

    Usa a inversão analítica de Scardovelli & Zaleski (2000) no retângulo
    refletido (coeficientes positivos) e depois desfaz as reflexões.
    """
    c1o = nx * wx
    c2o = ny * wy
    c1 = abs(c1o)
    c2 = abs(c2o)
    s = c1 + c2
    m1 = min(c1, c2) / s
    m2 = 1.0 - m1
    v1 = m1 / (2.0 * m2)                   # fração no fim do ramo triangular
    if f <= v1:
        al = math.sqrt(2.0 * m1 * m2 * f)
    elif f <= 1.0 - v1:
        al = f * m2 + 0.5 * m1
    else:
        al = 1.0 - math.sqrt(2.0 * m1 * m2 * (1.0 - f))
    # desfaz a normalização e as reflexões:  a_orig = a_refl + min(c1o,0) + min(c2o,0)
    return al * s + min(c1o, 0.0) + min(c2o, 0.0)


# ===========================================================================
# 2. RECONSTRUÇÃO ELVIRA (Pilliod & Puckett, 2004)
# ===========================================================================

@njit(cache=True)
def elvira_celula(F, dx, dy):
    """Reconstrói a interface PLIC da célula central de um bloco 3x3.

    F[a, b]: frações de volume do bloco, a = deslocamento em x (0,1,2),
             b = deslocamento em y (0,1,2); a célula central é F[1, 1].

    Passos do ELVIRA:
      1. Somas por coluna H_a = dy * sum_b F[a,b] (alturas da interface
         vista como y = y(x)) e somas por linha W_b = dx * sum_a F[a,b]
         (interface vista como x = x(y)).
      2. Seis inclinações candidatas: diferenças para trás, centrada e
         para frente de H (3 candidatas) e de W (3 candidatas).
      3. Cada inclinação dá uma normal candidata. Para interface y = y(x)
         com fluido abaixo, n = (-dH/dx, +1); com fluido acima,
         n = (-dH/dx, -1). Analogamente, para x = x(y): n = (+-1, -dW/dy).
         O sinal (lado do fluido) é estimado pelo gradiente de Youngs.
         Por robustez (estruturas finas, como a fenda de Zalesak), as duas
         orientações de cada candidata são testadas: a escolha do menor
         erro descarta automaticamente a orientação errada.
      4. Para cada normal candidata, calcula d de modo que a reta reproduza
         EXATAMENTE a fração da célula central (constante_reta).
      5. Estende essa reta ao bloco 3x3 inteiro e calcula as frações que
         ela produziria nas 9 células; erro = soma dos quadrados (norma L2)
         das diferenças em relação às frações reais.
      6. Escolhe a candidata de menor erro. Por construção, o ELVIRA
         reproduz exatamente qualquer interface reta (2ª ordem).
    Retorna (nx, ny, d) em coordenadas locais da célula central.
    """
    # --- passo 1: alturas (somas por coluna) e larguras (somas por linha)
    H0 = (F[0, 0] + F[0, 1] + F[0, 2]) * dy
    H1 = (F[1, 0] + F[1, 1] + F[1, 2]) * dy
    H2 = (F[2, 0] + F[2, 1] + F[2, 2]) * dy
    W0 = (F[0, 0] + F[1, 0] + F[2, 0]) * dx
    W1 = (F[0, 1] + F[1, 1] + F[2, 1]) * dx
    W2 = (F[0, 2] + F[1, 2] + F[2, 2]) * dx

    # --- orientação inicial pelo gradiente de Youngs (pesos 1-2-1)
    gx = ((F[2, 0] + 2.0 * F[2, 1] + F[2, 2])
          - (F[0, 0] + 2.0 * F[0, 1] + F[0, 2])) / dx
    gy = ((F[0, 2] + 2.0 * F[1, 2] + F[2, 2])
          - (F[0, 0] + 2.0 * F[1, 0] + F[2, 0])) / dy
    sx = -1.0 if gx > 0.0 else 1.0     # fluido à esquerda  -> normal para +x
    sy = -1.0 if gy > 0.0 else 1.0     # fluido embaixo     -> normal para +y

    # --- passos 2 e 3: seis normais candidatas (não normalizadas)
    cand = np.empty((6, 2))
    cand[0, 0] = -(H2 - H0) / (2.0 * dx); cand[0, 1] = sy    # centrada em x
    cand[1, 0] = -(H1 - H0) / dx;         cand[1, 1] = sy    # para trás em x
    cand[2, 0] = -(H2 - H1) / dx;         cand[2, 1] = sy    # para frente em x
    cand[3, 0] = sx; cand[3, 1] = -(W2 - W0) / (2.0 * dy)    # centrada em y
    cand[4, 0] = sx; cand[4, 1] = -(W1 - W0) / dy            # para trás em y
    cand[5, 0] = sx; cand[5, 1] = -(W2 - W1) / dy            # para frente em y

    fc = F[1, 1]
    melhor_erro = 1.0e300
    bnx = 0.0
    bny = 1.0
    bd = 0.0
    for c in range(6):
        for s in range(2):                       # as duas orientações
            sgn = 1.0 - 2.0 * s
            nx = sgn * cand[c, 0]
            ny = sgn * cand[c, 1]
            nrm = math.sqrt(nx * nx + ny * ny)
            nx /= nrm
            ny /= nrm
            # --- passo 4: reta que conserva o volume da célula central
            d = constante_reta(nx, ny, fc, dx, dy)
            # --- passo 5: erro L2 da reta estendida ao bloco 3x3
            err = 0.0
            for a in range(3):
                for b in range(3):
                    fa = area_frac(nx, ny, d, (a - 1) * dx, (b - 1) * dy, dx, dy)
                    err += (fa - F[a, b]) ** 2
            # --- passo 6: guarda a melhor candidata
            if err < melhor_erro:
                melhor_erro = err
                bnx = nx
                bny = ny
                bd = d
    return bnx, bny, bd


@njit(cache=True)
def reconstruir(fp, nrx, nry, dr, Nx, Ny, dx, dy, eps):
    """Aplica o ELVIRA a todas as células mistas do domínio.

    fp é o campo f com uma camada de células fantasma (índices 0 e N+1);
    as células reais têm índices 1..Nx e 1..Ny. Guarda a normal (nrx, nry)
    e a constante dr da reta de cada célula mista.
    """
    for i in range(1, Nx + 1):
        for j in range(1, Ny + 1):
            fc = fp[i, j]
            if fc > eps and fc < 1.0 - eps:
                nx, ny, d = elvira_celula(fp[i - 1:i + 2, j - 1:j + 2], dx, dy)
                nrx[i, j] = nx
                nry[i, j] = ny
                dr[i, j] = d


# ===========================================================================
# 2b. RECONSTRUÇÃO PLIC POR APRENDIZADO DE MÁQUINA (PatchCNN / PatchMLP)
# ===========================================================================
#
# Substitui APENAS a escolha da normal. A constante d vem de constante_reta,
# portanto o volume da célula central é conservado exatamente (como no ELVIRA).
# O torch só é importado se um modelo ML for pedido: sem --comparar/--ml, o
# código continua funcionando sem torch.

# Valores padrão copiados do hexbin_correlation_report.py (ajuste via CLI).
CKPT_DIR_PADRAO = {
    "cnn": r"C:\IC-VOF-PLIC-alt\IC-VOF-PLIC-alt\out",
    "mlp": r"C:\IC-VOF-PLIC-alt\IC-VOF-PLIC-alt\New_PatchCNN\out",
}


def _classes_modelo():
    """Definições dos modelos (idênticas às do treino / hexbin_correlation_report.py)."""
    import torch
    import torch.nn as nn

    class PatchCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(32, 64),
                nn.ReLU(),
                nn.Linear(64, 2),
            )

        def forward(self, x):
            x = self.net(x)
            return x / (torch.norm(x, dim=1, keepdim=True) + 1e-8)

    class PatchMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(9, 64),
                nn.ReLU(),
                nn.Linear(64, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 2),
            )

        def forward(self, x):
            x = self.net(x)
            return x / (torch.norm(x, dim=1, keepdim=True) + 1e-8)

    return {"cnn": PatchCNN, "mlp": PatchMLP}


def _epoca_do_arquivo(caminho):
    m = re.search(r"_epoch_(\d+)\.pth$", os.path.basename(caminho))
    if not m:
        raise ValueError(f"Não foi possível ler a época de {caminho}")
    return int(m.group(1))


def carregar_modelo_ml(tipo, ckpt=None, dir_ckpt=None, prefixo="checkpoint",
                       indice=79, device="cpu"):
    """Carrega um checkpoint e devolve (predizer, caminho, época).

    Sem 'ckpt' explícito, procura <dir_ckpt>/<prefixo>_epoch_*.pth, ordena por
    época e usa o arquivo de posição 'indice' (mesma regra do
    hexbin_correlation_report.py: files[min(79, len(files) - 1)]; use -1 para
    o último). 'predizer' recebe um array float32 (n, 1, 3, 3) e devolve (n, 2).
    """
    import torch
    classe = _classes_modelo()[tipo]
    if ckpt is None:
        padrao = os.path.join(dir_ckpt, f"{prefixo}_epoch_*.pth")
        arquivos = glob.glob(padrao)
        if not arquivos:
            raise FileNotFoundError(f"Nenhum checkpoint encontrado em: {padrao}")
        arquivos.sort(key=_epoca_do_arquivo)
        ckpt = arquivos[min(indice, len(arquivos) - 1)]
    ck = torch.load(ckpt, map_location=device)
    modelo = classe().to(device)
    modelo.load_state_dict(ck["model_state_dict"])
    modelo.eval()
    epoca = ck.get("epoch", _epoca_do_arquivo(ckpt))

    def predizer(P):
        with torch.no_grad():
            return modelo(torch.from_numpy(P).to(device)).cpu().numpy()

    return predizer, ckpt, epoca


# --- orientação do bloco 3x3 e da normal (grupo D4) --------------------------
# k (0..7): bit0 = transpõe o bloco, bit1 = inverte as linhas, bit2 = inverte
#           as colunas (aplicado ao bloco F[a, b] ANTES de entrar na rede).
# m (0..7): bit0 = troca (nx, ny), bit1 = nega nx, bit2 = nega ny
#           (aplicado à saída da rede para obter a normal no referencial do código).

def transformar_patches(P, k):
    """P: (n, 3, 3). Aplica a orientação k ao bloco."""
    if k & 1:
        P = P.transpose(0, 2, 1)
    if k & 2:
        P = P[:, ::-1, :]
    if k & 4:
        P = P[:, :, ::-1]
    return P


def transformar_normais(out, m):
    """out: (n, 2) saída da rede. Devolve (nx, ny) no referencial do código."""
    nx, ny = out[:, 0], out[:, 1]
    if m & 1:
        nx, ny = ny, nx
    if m & 2:
        nx = -nx
    if m & 4:
        ny = -ny
    return nx, ny


_OFF3 = np.arange(3)


def extrair_patches(fp, ii, jj):
    """Blocos 3x3 F[a, b] = fp[i-1+a, j-1+b] das células (ii, jj) -> (n, 3, 3)."""
    return fp[(ii[:, None, None] - 1 + _OFF3[None, :, None]),
              (jj[:, None, None] - 1 + _OFF3[None, None, :])]


@njit(cache=True)
def preencher_retas(fp, ii, jj, nx, ny, nrx, nry, dr, dx, dy):
    """Guarda a normal da rede e calcula d de modo que a reta conserve a
    fração da célula (mesma etapa 4 do ELVIRA)."""
    for p in range(ii.shape[0]):
        i = ii[p]
        j = jj[p]
        nrx[i, j] = nx[p]
        nry[i, j] = ny[p]
        dr[i, j] = constante_reta(nx[p], ny[p], fp[i, j], dx, dy)


class ReconstrutorElvira:
    """Invólucro do ELVIRA com a mesma interface do reconstrutor ML."""
    rotulo = "ELVIRA"

    def __call__(self, fp, nrx, nry, dr, Nx, Ny, dx, dy, eps):
        reconstruir(fp, nrx, nry, dr, Nx, Ny, dx, dy, eps)


class ReconstrutorML:
    """Reconstrução PLIC com a normal dada por uma rede neural.

    Coleta os blocos 3x3 de TODAS as células mistas, faz uma única chamada
    em lote à rede e depois calcula d célula a célula (compilado com numba).
    """

    def __init__(self, predizer, rotulo="ML", k=0, m=0):
        self.predizer, self.rotulo, self.k, self.m = predizer, rotulo, k, m

    def normais(self, P):
        """P: (n, 3, 3) no referencial do código -> (nx, ny) unitárias."""
        Pm = np.ascontiguousarray(transformar_patches(P, self.k), dtype=np.float32)[:, None]
        out = np.asarray(self.predizer(Pm), dtype=np.float64)
        nx, ny = transformar_normais(out, self.m)
        nrm = np.hypot(nx, ny)
        ruim = nrm < 1.0e-12                       # saída nula (não esperado)
        nx = np.where(ruim, 0.0, nx / np.where(ruim, 1.0, nrm))
        ny = np.where(ruim, 1.0, ny / np.where(ruim, 1.0, nrm))
        return nx, ny

    def __call__(self, fp, nrx, nry, dr, Nx, Ny, dx, dy, eps):
        c = fp[1:Nx + 1, 1:Ny + 1]
        ii, jj = np.nonzero((c > eps) & (c < 1.0 - eps))
        if ii.size == 0:
            return
        ii = (ii + 1).astype(np.int64)             # índices com camada fantasma
        jj = (jj + 1).astype(np.int64)
        nx, ny = self.normais(extrair_patches(fp, ii, jj))
        preencher_retas(fp, ii, jj, nx, ny, nrx, nry, dr, dx, dy)


def patches_de_retas(n, seed=1):
    """n retas aleatórias (normal para fora do fluido, f central em [0.02, 0.98])
    e os blocos 3x3 exatos que elas produzem, em células unitárias."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(0.0, 2.0 * math.pi, n)
    fc = rng.uniform(0.02, 0.98, n)
    nx, ny = np.cos(th), np.sin(th)
    P = np.empty((n, 3, 3))
    for p in range(n):
        d = constante_reta(nx[p], ny[p], fc[p], 1.0, 1.0)
        for a in range(3):
            for b in range(3):
                P[p, a, b] = area_frac(nx[p], ny[p], d, a - 1.0, b - 1.0, 1.0, 1.0)
    return P, nx, ny


def calibrar_ml(predizer, n=3000, seed=1, rotulo="ML", verbose=True):
    """Descobre (k, m): a orientação do bloco e a transformação da normal para
    as quais a rede recupera melhor a normal de retas conhecidas (8 x 8 = 64
    combinações). Devolve (k, m, erro_medio_graus)."""
    P, nx, ny = patches_de_retas(n, seed)
    res = []
    for k in range(8):
        Pm = np.ascontiguousarray(transformar_patches(P, k), dtype=np.float32)[:, None]
        out = np.asarray(predizer(Pm), dtype=np.float64)
        for m in range(8):
            ax, ay = transformar_normais(out, m)
            c = (ax * nx + ay * ny) / np.maximum(np.hypot(ax, ay), 1.0e-12)
            ang = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
            res.append((ang.mean(), np.median(ang), k, m))
    res.sort()
    melhor, segundo = res[0], res[1]
    ident = next(r for r in res if r[2] == 0 and r[3] == 0)
    if verbose:
        print(f"[calibração {rotulo}] {n} retas aleatórias; erro angular médio / mediano (graus)")
        print(f"   melhor   (k={melhor[2]}, m={melhor[3]}): {melhor[0]:7.2f} / {melhor[1]:7.2f}")
        print(f"   2º melhor(k={segundo[2]}, m={segundo[3]}): {segundo[0]:7.2f} / {segundo[1]:7.2f}")
        print(f"   identidade (k=0, m=0):       {ident[0]:7.2f} / {ident[1]:7.2f}")
        if melhor[0] > 20.0:
            print("   AVISO: mesmo a melhor orientação tem erro alto; confira o "
                  "checkpoint, o modelo (cnn/mlp) e a convenção dos dados de treino.")
        elif segundo[0] < 1.5 * melhor[0] + 1.0:
            print("   AVISO: o 2º melhor empata com o melhor. Isso é normal se a rede for "
                  "(quase) simétrica sob a troca x<->y (ex.: k=1,m=0 equivale a k=0,m=1); se não, "
                  "force a orientação com --ml-transf K M.")
    return melhor[2], melhor[3], melhor[0]


# ===========================================================================
# 3. ADVECÇÃO GEOMÉTRICA DIRECIONAL (Puckett et al., 1997; Pilliod & Puckett, 2004)
# ===========================================================================
#
# Malha MAC: f no centro das células; u[k, j] na face vertical x = k*dx
# (k = 0..Nx), entre as células reais k-1 e k (índices com fantasma k e k+1);
# v[i, k] na face horizontal y = k*dy (k = 0..Ny), entre as células reais
# k-1 e k. As velocidades estão exatamente onde os fluxos são calculados.

@njit(cache=True)
def varredura_x(fp, fnew, G, u, dt, dx, dy, Nx, Ny, nrx, nry, dr, eps, implicita):
    """Uma varredura na direção x. Devolve a massa (em fração de célula)
    retirada/adicionada pelo corte de f em [0, 1] (diagnóstico)."""
    # --- passo (b): fluxos geométricos nas faces verticais
    for k in range(Nx + 1):
        for j in range(Ny):
            uf = u[k, j]
            if uf == 0.0:
                G[k, j] = 0.0
                continue
            w = abs(uf) * dt                 # largura da região fluxada
            if uf > 0.0:
                p = k                        # célula doadora: à esquerda da face
                x0 = dx - w                  # faixa [dx - w, dx] da doadora
            else:
                p = k + 1                    # célula doadora: à direita da face
                x0 = 0.0                     # faixa [0, w] da doadora
            fd = fp[p, j + 1]
            if fd <= eps:                    # doadora vazia: nada passa
                vol = 0.0
            elif fd >= 1.0 - eps:            # doadora cheia: a faixa toda passa
                vol = w * dy
            else:                            # doadora mista: volume sob a reta PLIC
                vol = area_frac(nrx[p, j + 1], nry[p, j + 1], dr[p, j + 1],
                                x0, 0.0, w, dy) * w * dy
            # fluxo em fração do volume da célula, com o sinal de u
            G[k, j] = math.copysign(vol / (dx * dy), uf)

    # --- passo (c): atualização conservativa + correção de divergente.
    # O campo 1D de uma varredura não tem divergente nulo; o termo com
    # Du = (dt/dx)(u_{i+1/2} - u_{i-1/2}) compensa essa "compressibilidade"
    # (numa célula cheia mantém f = 1 mesmo com du/dx != 0).
    #   implícita (1a varredura): f~ = (f - dG) / (1 - Du)
    #   explícita (2a varredura): f  = f~ - dG + f~ Du
    c = dt / dx
    clip = 0.0
    for i in range(1, Nx + 1):
        for j in range(1, Ny + 1):
            fo = fp[i, j]
            dG = G[i, j - 1] - G[i - 1, j - 1]
            Du = c * (u[i, j - 1] - u[i - 1, j - 1])
            if implicita:
                val = (fo - dG) / (1.0 - Du)
            else:
                val = fo - dG + fo * Du
            # --- passo (d): limitação a [0, 1] e limpeza de resíduos
            if val < eps:
                clip += val
                val = 0.0
            elif val > 1.0 - eps:
                clip += val - 1.0
                val = 1.0
            fnew[i, j] = val
    return clip


@njit(cache=True)
def varredura_y(fp, fnew, G, v, dt, dx, dy, Nx, Ny, nrx, nry, dr, eps, implicita):
    """Uma varredura na direção y (análoga à varredura_x)."""
    # --- passo (b): fluxos geométricos nas faces horizontais
    for i in range(Nx):
        for k in range(Ny + 1):
            vf = v[i, k]
            if vf == 0.0:
                G[i, k] = 0.0
                continue
            w = abs(vf) * dt
            if vf > 0.0:
                p = k                        # doadora: abaixo da face
                y0 = dy - w
            else:
                p = k + 1                    # doadora: acima da face
                y0 = 0.0
            fd = fp[i + 1, p]
            if fd <= eps:
                vol = 0.0
            elif fd >= 1.0 - eps:
                vol = w * dx
            else:
                vol = area_frac(nrx[i + 1, p], nry[i + 1, p], dr[i + 1, p],
                                0.0, y0, dx, w) * w * dx
            G[i, k] = math.copysign(vol / (dx * dy), vf)

    # --- passo (c): implícita: f~ = (f - dG)/(1 - Dv);  explícita: f = f~ - dG + f~ Dv
    c = dt / dy
    clip = 0.0
    for i in range(1, Nx + 1):
        for j in range(1, Ny + 1):
            fo = fp[i, j]
            dG = G[i - 1, j] - G[i - 1, j - 1]
            Dv = c * (v[i - 1, j] - v[i - 1, j - 1])
            if implicita:
                val = (fo - dG) / (1.0 - Dv)
            else:
                val = fo - dG + fo * Dv
            # --- passo (d)
            if val < eps:
                clip += val
                val = 0.0
            elif val > 1.0 - eps:
                clip += val - 1.0
                val = 1.0
            fnew[i, j] = val
    return clip


# ===========================================================================
# 4. CASOS-TESTE: forma inicial e campo de velocidade
# ===========================================================================

def sdf_zalesak(x, y, xc=0.5, yc=0.75, R=0.15, larg=0.05, alt=0.25):
    """Distância com sinal (negativa dentro) do disco fendido.
    Forma = disco MENOS retângulo da fenda => max(sd_disco, -sd_fenda).
    A fenda vai da base do disco (y = yc - R) até y = yc - R + alt."""
    sd_disco = np.hypot(x - xc, y - yc) - R
    # retângulo da fenda: centro (xc, yc - R + alt/2), semi-eixos (larg/2, alt/2)
    qx = np.abs(x - xc) - 0.5 * larg
    qy = np.abs(y - (yc - R + 0.5 * alt)) - 0.5 * alt
    sd_fenda = (np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
                + np.minimum(np.maximum(qx, qy), 0.0))
    return np.maximum(sd_disco, -sd_fenda)


def sdf_circulo(x, y, xc=0.5, yc=0.75, R=0.15):
    """Distância com sinal (negativa dentro) do círculo."""
    return np.hypot(x - xc, y - yc) - R


def fracao_inicial(sdf, Nx, Ny, dx, dy, nsub=100):
    """Fração de volume inicial por subamostragem.

    1. Avalia a distância com sinal no centro de cada célula.
    2. Células com |sdf| maior que a semidiagonal estão inteiramente dentro
       (f = 1) ou fora (f = 0). (A sdf usada nunca superestima a distância.)
    3. Nas demais (cortadas pela interface), f = fração de nsub x nsub
       pontos de subamostragem que caem dentro da forma.
    """
    xc = (np.arange(Nx) + 0.5) * dx
    yc = (np.arange(Ny) + 0.5) * dy
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    s = sdf(X, Y)
    f = (s < 0.0).astype(float)
    semidiag = 0.5 * math.hypot(dx, dy)
    sub = (np.arange(nsub) + 0.5) / nsub
    SX, SY = np.meshgrid(sub * dx, sub * dy, indexing="ij")
    for i, j in np.argwhere(np.abs(s) <= 1.05 * semidiag):
        f[i, j] = np.mean(sdf(i * dx + SX, j * dy + SY) < 0.0)
    return f


def psi_rotacao(x, y, periodo=1.0):
    """Função corrente da rotação de corpo rígido em torno de (0.5, 0.5):
    u = -w (y - 0.5), v = w (x - 0.5), w = 2 pi / periodo.
    Convenção: u = d(psi)/dy, v = -d(psi)/dx."""
    w = 2.0 * math.pi / periodo
    return -0.5 * w * ((x - 0.5) ** 2 + (y - 0.5) ** 2)


def psi_vortice(x, y):
    """Função corrente do 'single vortex' (Rider & Kothe, 1998), sem o fator
    temporal: u = -sin^2(pi x) sin(2 pi y), v = sin^2(pi y) sin(2 pi x)."""
    return -(1.0 / math.pi) * np.sin(math.pi * x) ** 2 * np.sin(math.pi * y) ** 2


def velocidade_mac(psi, Nx, Ny, dx, dy):
    """Velocidades nas faces MAC a partir da função corrente nos NÓS da malha:
        u[k, j] = (psi(x_k, y_{j+1}) - psi(x_k, y_j)) / dy
        v[i, k] = -(psi(x_{i+1}, y_k) - psi(x_i, y_k)) / dx
    Assim o divergente discreto de cada célula é nulo à precisão de máquina
    (os termos de psi se cancelam aos pares), o que é essencial para que a
    advecção direcional preserve bem a massa."""
    xn = np.arange(Nx + 1) * dx
    yn = np.arange(Ny + 1) * dy
    XN, YN = np.meshgrid(xn, yn, indexing="ij")
    P = psi(XN, YN)                       # (Nx+1, Ny+1)
    u = (P[:, 1:] - P[:, :-1]) / dy       # (Nx+1, Ny)
    v = -(P[1:, :] - P[:-1, :]) / dx      # (Nx, Ny+1)
    return u, v


def contorno_exato(caso, n=720):
    """Polilinha fechada do contorno exato da forma inicial (para comparação
    visual no ParaView)."""
    if caso == "zalesak":
        xc, yc, R, larg, alt = 0.5, 0.75, 0.15, 0.05, 0.25
        h = 0.5 * larg
        yb = yc - math.sqrt(R * R - h * h)            # fenda corta o círculo aqui
        t1 = math.atan2(yb - yc, h)                   # canto direito da fenda
        t2 = math.atan2(yb - yc, -h) + 2.0 * math.pi  # canto esquerdo da fenda
        t = np.linspace(t1, t2, n)
        pts = list(zip(xc + R * np.cos(t), yc + R * np.sin(t)))
        ytop = yc - R + alt
        pts += [(xc - h, ytop), (xc + h, ytop), (xc + h, yb)]
    else:
        t = np.linspace(0.0, 2.0 * math.pi, n + 1)
        pts = list(zip(0.5 + 0.15 * np.cos(t), 0.75 + 0.15 * np.sin(t)))
    return np.array(pts)


# ===========================================================================
# 4b. ERRO GEOMÉTRICO: distância entre a interface PLIC e a interface exata
# ===========================================================================
#
# As normas de f (seção 6) medem erro de VOLUME por célula; aqui se mede o
# erro de POSIÇÃO da interface, em unidades de comprimento. Com
#   Gh = interface numérica (segmentos PLIC), comprimento Lh,
#   G  = interface exata, comprimento L,
#   d(x, A) = distância do ponto x ao conjunto A,
# definem-se (medidas SIMÉTRICAS, nos dois sentidos):
#   E1   = [ int_Gh d(x,G) ds + int_G d(x,Gh) ds ] / (Lh + L)
#   E2   = sqrt( [ int_Gh d(x,G)^2 ds + int_G d(x,Gh)^2 ds ] / (Lh + L) )
#   Einf = max( max_Gh d(x,G), max_G d(x,Gh) )   (distância de Hausdorff)
# O sentido exata -> numérica é indispensável: sem ele, um pedaço de
# interface que desapareceu (filamento perdido) não seria penalizado.
# As integrais sobre Gh usam quadratura de Gauss-Legendre (5 pontos) em cada
# segmento; as integrais sobre G usam a regra do ponto médio numa
# subdivisão fina da curva exata (passo h/20).

_GL_X, _GL_W = np.polynomial.legendre.leggauss(5)
_GL_X = 0.5 * (_GL_X + 1.0)          # pontos de Gauss em [0, 1]
_GL_W = 0.5 * _GL_W                  # pesos correspondentes (somam 1)


def dist_ponto_segmento(px, py, ax, ay, bx, by):
    """Distância (vetorizada, com broadcasting) dos pontos (px, py) aos
    segmentos [a, b]: projeta o ponto na reta do segmento e limita o
    parâmetro da projeção a [0, 1]."""
    ex, ey = bx - ax, by - ay
    l2 = ex * ex + ey * ey
    t = ((px - ax) * ex + (py - ay) * ey) / np.where(l2 > 0.0, l2, 1.0)
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(px - ax - t * ex, py - ay - t * ey)


class InterfaceExata:
    """Interface exata de cada caso-teste, em função do tempo.

    - zalesak: a forma só gira (rotação de corpo rígido com ângulo w t em
      torno de (0.5, 0.5)), logo é conhecida em QUALQUER instante: basta
      girar o ponto de volta (ângulo -w t) e medir a distância à forma de
      referência.
    - vortice: a forma exata só é conhecida em t = 0 e t = T (círculo).
    """

    def __init__(self, caso, T):
        self.caso, self.T = caso, T
        self.w = 2.0 * math.pi / T                     # velocidade angular (zalesak)
        # geometria de referência
        self.xc, self.yc, self.R = 0.5, 0.75, 0.15
        self.h, self.alt = 0.025, 0.25                 # semi-largura e altura da fenda
        self.yb = self.yc - math.sqrt(self.R ** 2 - self.h ** 2)   # fenda x círculo
        self.ytop = self.yc - self.R + self.alt
        # ângulos dos cantos inferiores da fenda (o arco exclui (thL, thR))
        self.thR = math.atan2(self.yb - self.yc, self.h)
        self.thL = math.atan2(self.yb - self.yc, -self.h)

    def conhecida(self, t):
        if self.caso == "zalesak":
            return True
        tol = 1e-9 * self.T
        return abs(t) < tol or abs(t - self.T) < tol

    def _para_referencia(self, x, y, t):
        """Leva pontos do instante t para a configuração de referência."""
        if self.caso != "zalesak" or t == 0.0:
            return x, y
        c, s = math.cos(-self.w * t), math.sin(-self.w * t)
        X, Y = x - 0.5, y - 0.5
        return 0.5 + c * X - s * Y, 0.5 + s * X + c * Y

    def distancia(self, x, y, t):
        """Distância (sem sinal) dos pontos (x, y) à interface exata em t."""
        x, y = self._para_referencia(np.asarray(x, float), np.asarray(y, float), t)
        rx, ry = x - self.xc, y - self.yc
        r = np.hypot(rx, ry)
        if self.caso == "vortice":
            return np.abs(r - self.R)
        # --- disco fendido: fronteira = arco + 3 segmentos da fenda
        # (a) arco: se o ângulo do ponto cai fora da abertura da fenda, a
        #     distância ao arco é |r - R|; senão, é a distância ao canto
        #     mais próximo (extremos do arco).
        th = np.arctan2(ry, rx)
        na_abertura = (th > self.thL) & (th < self.thR)
        d_cantos = np.minimum(np.hypot(x - (self.xc - self.h), y - self.yb),
                              np.hypot(x - (self.xc + self.h), y - self.yb))
        d = np.where(na_abertura, d_cantos, np.abs(r - self.R))
        # (b) paredes e fundo da fenda
        xl, xr = self.xc - self.h, self.xc + self.h
        for (ax, ay, bx, by) in ((xl, self.yb, xl, self.ytop),
                                 (xl, self.ytop, xr, self.ytop),
                                 (xr, self.ytop, xr, self.yb)):
            d = np.minimum(d, dist_ponto_segmento(x, y, ax, ay, bx, by))
        return d

    def amostras(self, t, ds):
        """Pontos médios e comprimentos de uma subdivisão da curva exata no
        instante t, com passo <= ds (para integrar ao longo de G)."""
        pts = contorno_exato(self.caso, n=4000)
        pts = np.vstack([pts, pts[:1]])                # fecha a curva
        mids, lens = [], []
        for p, q in zip(pts[:-1], pts[1:]):
            L = math.hypot(*(q - p))
            if L == 0.0:
                continue
            m = max(1, int(math.ceil(L / ds)))
            s = (np.arange(m) + 0.5) / m
            mids.append(p + s[:, None] * (q - p))
            lens.append(np.full(m, L / m))
        mids, lens = np.vstack(mids), np.concatenate(lens)
        if self.caso == "zalesak" and t != 0.0:       # gira a curva até o instante t
            c, s_ = math.cos(self.w * t), math.sin(self.w * t)
            X, Y = mids[:, 0] - 0.5, mids[:, 1] - 0.5
            mids = np.column_stack([0.5 + c * X - s_ * Y, 0.5 + s_ * X + c * Y])
        return mids, lens


def erro_geometrico(pts, exata, t, h):
    """Calcula E1, E2 e Einf (definidos acima) entre os segmentos PLIC 'pts'
    ((2L, 2): extremos consecutivos de cada segmento) e a interface exata no
    instante t. Devolve também a distância média e máxima por segmento
    (para gravar no VTK da interface)."""
    A, B = pts[0::2], pts[1::2]
    nseg = len(A)
    if nseg == 0:
        return dict(E1=np.inf, E2=np.inf, Einf=np.inf), np.zeros(0), np.zeros(0)
    comp = np.hypot(*(B - A).T)                                  # comprimento de cada segmento

    # --- (a) numérica -> exata: Gauss-Legendre ao longo de cada segmento
    qx = A[:, 0:1] + _GL_X[None, :] * (B[:, 0:1] - A[:, 0:1])  # (nseg, 5)
    qy = A[:, 1:2] + _GL_X[None, :] * (B[:, 1:2] - A[:, 1:2])
    dq = exata.distancia(qx, qy, t)
    dA = exata.distancia(A[:, 0], A[:, 1], t)                   # extremos (para o máximo)
    dB = exata.distancia(B[:, 0], B[:, 1], t)
    seg_media = dq @ _GL_W                                       # média de d em cada segmento
    seg_max = np.maximum(dq.max(axis=1), np.maximum(dA, dB))
    I1a = np.sum(comp * seg_media)
    I2a = np.sum(comp * ((dq ** 2) @ _GL_W))
    Ma = seg_max.max()

    # --- (b) exata -> numérica: distância de cada amostra da curva exata ao
    #     segmento PLIC mais próximo (força bruta vetorizada, em blocos)
    mids, lens = exata.amostras(t, h / 20.0)
    db = np.empty(len(mids))
    for i0 in range(0, len(mids), 512):
        m = mids[i0:i0 + 512]
        dd = dist_ponto_segmento(m[:, 0:1], m[:, 1:2],
                                 A[None, :, 0], A[None, :, 1], B[None, :, 0], B[None, :, 1])
        db[i0:i0 + 512] = dd.min(axis=1)
    I1b = np.sum(lens * db)
    I2b = np.sum(lens * db ** 2)
    Mb = db.max()

    Ltot = comp.sum() + lens.sum()
    res = dict(E1=(I1a + I1b) / Ltot, E2=math.sqrt((I2a + I2b) / Ltot), Einf=max(Ma, Mb),
               Einf_num_exata=Ma, Einf_exata_num=Mb)
    return res, seg_media, seg_max


# ===========================================================================
# 5. SAÍDA: segmentos da interface e arquivos VTK / VTK XML / PVD / series
# ===========================================================================

def segmentos_interface(fp, nrx, nry, dr, Nx, Ny, dx, dy, eps=EPS):
    """Extrai, para cada célula mista, o segmento da reta PLIC contido na
    célula: avalia phi = n.x - d nos 4 cantos e interpola linearmente nas
    arestas em que phi troca de sinal (sempre 0 ou 2 cruzamentos)."""
    cantos = ((0.0, 0.0), (dx, 0.0), (dx, dy), (0.0, dy))
    pontos, info = [], []
    for i in range(1, Nx + 1):
        for j in range(1, Ny + 1):
            fc = fp[i, j]
            if not (eps < fc < 1.0 - eps):
                continue
            nx, ny, d = nrx[i, j], nry[i, j], dr[i, j]
            phi = [nx * cx + ny * cy - d for cx, cy in cantos]
            x0, y0 = (i - 1) * dx, (j - 1) * dy
            cruz = []
            for e in range(4):
                a, b = e, (e + 1) % 4
                if (phi[a] > 0.0) != (phi[b] > 0.0):
                    t = phi[a] / (phi[a] - phi[b])
                    cruz.append((x0 + cantos[a][0] + t * (cantos[b][0] - cantos[a][0]),
                                 y0 + cantos[a][1] + t * (cantos[b][1] - cantos[a][1])))
            if len(cruz) == 2:
                pontos.extend(cruz)
                info.append((fc, nx, ny))
    return np.array(pontos).reshape(-1, 2), np.array(info).reshape(-1, 3)


def _fmt(a):
    return "\n".join(" ".join(f"{x:.12g}" for x in linha) for linha in np.atleast_2d(a))


def escrever_campo_vtk(nome, f, uc, vc, dx, dy, t, extras=None):
    """Campo f (e velocidade no centro) em legacy VTK, STRUCTURED_POINTS,
    com dados por célula. Ordem dos valores: x varia mais rápido."""
    Nx, Ny = f.shape
    with open(nome, "w") as arq:
        arq.write("# vtk DataFile Version 3.0\n")
        arq.write(f"VOF-ELVIRA fracao de volume t={t:.8g}\nASCII\n")
        arq.write("DATASET STRUCTURED_POINTS\n")
        arq.write(f"DIMENSIONS {Nx + 1} {Ny + 1} 1\nORIGIN 0 0 0\n")
        arq.write(f"SPACING {dx:.12g} {dy:.12g} 1\n")
        arq.write(f"CELL_DATA {Nx * Ny}\n")
        campos = {"f": f}
        if extras:
            campos.update(extras)
        for nome_c, c in campos.items():
            arq.write(f"SCALARS {nome_c} double 1\nLOOKUP_TABLE default\n")
            arq.write(_fmt(c.T.reshape(-1, 1)) + "\n")
        vel = np.column_stack([uc.T.ravel(), vc.T.ravel(), np.zeros(Nx * Ny)])
        arq.write("VECTORS velocidade double\n" + _fmt(vel) + "\n")


def escrever_campo_vti(nome, f, uc, vc, dx, dy, t, extras=None):
    """Mesmo campo em VTK XML ImageData (.vti), para uso com .pvd."""
    Nx, Ny = f.shape
    campos = {"f": f}
    if extras:
        campos.update(extras)
    with open(nome, "w") as arq:
        arq.write('<?xml version="1.0"?>\n<VTKFile type="ImageData" version="1.0" '
                  'byte_order="LittleEndian">\n')
        arq.write(f'<ImageData WholeExtent="0 {Nx} 0 {Ny} 0 0" Origin="0 0 0" '
                  f'Spacing="{dx:.12g} {dy:.12g} 1">\n')
        arq.write(f'<FieldData><DataArray type="Float64" Name="TimeValue" '
                  f'NumberOfTuples="1" format="ascii">{t:.12g}</DataArray></FieldData>\n')
        arq.write(f'<Piece Extent="0 {Nx} 0 {Ny} 0 0">\n<CellData Scalars="f" Vectors="velocidade">\n')
        for nome_c, c in campos.items():
            arq.write(f'<DataArray type="Float64" Name="{nome_c}" format="ascii">\n')
            arq.write(_fmt(c.T.reshape(1, -1)) + "\n</DataArray>\n")
        vel = np.column_stack([uc.T.ravel(), vc.T.ravel(), np.zeros(Nx * Ny)])
        arq.write('<DataArray type="Float64" Name="velocidade" NumberOfComponents="3" format="ascii">\n')
        arq.write(_fmt(vel.reshape(1, -1)) + "\n</DataArray>\n")
        arq.write("</CellData>\n</Piece>\n</ImageData>\n</VTKFile>\n")


def escrever_linhas_vtk(nome, pts, info, t, titulo="Interface PLIC-ELVIRA", fechada=False,
                        extras=None):
    """Segmentos (ou polilinha) em legacy VTK POLYDATA.
    - pts: (2L, 2) pares de pontos (segmentos) ou (P, 2) polilinha se fechada=True.
    - info: (L, 3) com f, nx, ny por segmento (ou None).
    - extras: dicionário {nome: array (L,)} de escalares por segmento
      (p.ex. a distância à interface exata)."""
    P = len(pts)
    with open(nome, "w") as arq:
        arq.write("# vtk DataFile Version 3.0\n")
        arq.write(f"{titulo} t={t:.8g}\nASCII\nDATASET POLYDATA\n")
        arq.write(f"POINTS {P} double\n")
        if P:
            arq.write(_fmt(np.column_stack([pts, np.zeros(P)])) + "\n")
        if fechada:
            arq.write(f"LINES 1 {P + 2}\n{P + 1} " + " ".join(map(str, range(P))) + " 0\n")
            return
        L = P // 2
        arq.write(f"LINES {L} {3 * L}\n")
        for s in range(L):
            arq.write(f"2 {2 * s} {2 * s + 1}\n")
        if L and info is not None:
            arq.write(f"CELL_DATA {L}\nSCALARS f double 1\nLOOKUP_TABLE default\n")
            arq.write(_fmt(info[:, :1]) + "\n")
            nrm = np.column_stack([info[:, 1], info[:, 2], np.zeros(L)])
            arq.write("VECTORS normal double\n" + _fmt(nrm) + "\n")
            for nome_c, c in (extras or {}).items():
                arq.write(f"SCALARS {nome_c} double 1\nLOOKUP_TABLE default\n")
                arq.write(_fmt(np.reshape(c, (-1, 1))) + "\n")


def escrever_linhas_vtp(nome, pts, info, t, extras=None):
    """Segmentos da interface em VTK XML PolyData (.vtp), para uso com .pvd."""
    P = len(pts)
    L = P // 2
    with open(nome, "w") as arq:
        arq.write('<?xml version="1.0"?>\n<VTKFile type="PolyData" version="1.0" '
                  'byte_order="LittleEndian">\n<PolyData>\n')
        arq.write(f'<FieldData><DataArray type="Float64" Name="TimeValue" '
                  f'NumberOfTuples="1" format="ascii">{t:.12g}</DataArray></FieldData>\n')
        arq.write(f'<Piece NumberOfPoints="{P}" NumberOfVerts="0" NumberOfLines="{L}" '
                  'NumberOfStrips="0" NumberOfPolys="0">\n')
        arq.write('<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">\n')
        if P:
            arq.write(_fmt(np.column_stack([pts, np.zeros(P)]).reshape(1, -1)) + "\n")
        arq.write("</DataArray></Points>\n<Lines>\n")
        arq.write('<DataArray type="Int32" Name="connectivity" format="ascii">\n')
        arq.write(" ".join(map(str, range(P))) + "\n</DataArray>\n")
        arq.write('<DataArray type="Int32" Name="offsets" format="ascii">\n')
        arq.write(" ".join(str(2 * (s + 1)) for s in range(L)) + "\n</DataArray>\n</Lines>\n")
        if L:
            arq.write('<CellData Scalars="f" Vectors="normal">\n')
            arq.write('<DataArray type="Float64" Name="f" format="ascii">\n')
            arq.write(_fmt(info[:, 0].reshape(1, -1)) + "\n</DataArray>\n")
            nrm = np.column_stack([info[:, 1], info[:, 2], np.zeros(L)])
            arq.write('<DataArray type="Float64" Name="normal" NumberOfComponents="3" format="ascii">\n')
            arq.write(_fmt(nrm.reshape(1, -1)) + "\n</DataArray>\n")
            for nome_c, c in (extras or {}).items():
                arq.write(f'<DataArray type="Float64" Name="{nome_c}" format="ascii">\n')
                arq.write(_fmt(np.reshape(c, (1, -1))) + "\n</DataArray>\n")
            arq.write("</CellData>\n")
        arq.write("</Piece>\n</PolyData>\n</VTKFile>\n")


def escrever_pvd(nome, arquivos, tempos):
    """Coleção temporal .pvd (aponta para arquivos VTK XML)."""
    with open(nome, "w") as arq:
        arq.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" '
                  'byte_order="LittleEndian">\n<Collection>\n')
        for a, t in zip(arquivos, tempos):
            arq.write(f'  <DataSet timestep="{t:.12g}" group="" part="0" file="{a}"/>\n')
        arq.write("</Collection>\n</VTKFile>\n")


def escrever_series(nome, arquivos, tempos):
    """Série temporal JSON (.vtk.series) que o ParaView (>= 5.5) lê para
    arquivos legacy .vtk, associando cada arquivo ao seu tempo físico."""
    with open(nome, "w") as arq:
        json.dump({"file-series-version": "1.0",
                   "files": [{"name": a, "time": float(t)} for a, t in zip(arquivos, tempos)]},
                  arq, indent=1)


# ===========================================================================
# 6. LAÇO NO TEMPO
# ===========================================================================

def simular(caso="zalesak", N=64, cfl=0.5, T=None, n_saidas=20, dir_saida=None,
            xml=True, verbose=True, nsub=100, reconstrutor=None, metodo="elvira"):
    """Roda um caso-teste e devolve um dicionário com as métricas.

    reconstrutor: objeto chamável com a assinatura de 'reconstruir' (ELVIRA por
          padrão) ou um ReconstrutorML; metodo: nome usado nos rótulos/saídas.

    caso: 'zalesak' (rotação, T = período = 1) ou 'vortice' (single vortex,
          T = período de inversão, padrão 8).
    n_saidas: número de intervalos de saída (0 = só inicial e final).
    """
    # ---- 6.0 método de reconstrução (ELVIRA por padrão)
    rec = reconstrutor if reconstrutor is not None else ReconstrutorElvira()

    # ---- 6.1 malha MAC uniforme em [0,1]^2
    Nx = Ny = N
    dx, dy = 1.0 / Nx, 1.0 / Ny

    # ---- 6.2 condição inicial e campo de velocidade base nas faces
    if caso == "zalesak":
        T = 1.0 if T is None else T
        f0 = fracao_inicial(sdf_zalesak, Nx, Ny, dx, dy, nsub)
        u0, v0 = velocidade_mac(lambda x, y: psi_rotacao(x, y, T), Nx, Ny, dx, dy)
        fator_t = lambda t: 1.0                              # campo estacionário
    elif caso == "vortice":
        T = 8.0 if T is None else T
        f0 = fracao_inicial(sdf_circulo, Nx, Ny, dx, dy, nsub)
        u0, v0 = velocidade_mac(psi_vortice, Nx, Ny, dx, dy)
        fator_t = lambda t: math.cos(math.pi * t / T)        # inversão temporal
    else:
        raise ValueError(caso)

    # ---- 6.3 passo de tempo pela condição CFL das varreduras direcionais:
    #          max(|u| dt/dx, |v| dt/dy) <= cfl  (com fator temporal <= 1).
    #          O número de passos é arredondado para um número par, para que
    #          t = T/2 (máxima deformação no vórtice) seja um instante da malha.
    dt_cfl = cfl / max(np.abs(u0).max() / dx, np.abs(v0).max() / dy)
    nsteps = int(math.ceil(T / dt_cfl))
    nsteps += nsteps % 2
    dt = T / nsteps

    # ---- 6.4 arrays com uma camada de células fantasma (f = 0 fora do domínio)
    fp = np.zeros((Nx + 2, Ny + 2))
    fp[1:-1, 1:-1] = f0
    fnew = fp.copy()
    nrx = np.zeros_like(fp)
    nry = np.zeros_like(fp)
    dr = np.zeros_like(fp)
    Gx = np.zeros((Nx + 1, Ny))
    Gy = np.zeros((Nx, Ny + 1))

    massa0 = f0.sum() * dx * dy
    historico = [(0, 0.0, massa0, 0.0, 0.0)]
    clip_total = 0.0

    # ---- 6.4b interface exata e erro geométrico SÓ da reconstrução (t = 0):
    #      ELVIRA aplicado ao campo inicial, sem nenhuma advecção.
    exata = InterfaceExata(caso, T)
    h = min(dx, dy)
    rec(fp, nrx, nry, dr, Nx, Ny, dx, dy, EPS)
    pts0, _ = segmentos_interface(fp, nrx, nry, dr, Nx, Ny, dx, dy)
    geo_rec, _, _ = erro_geometrico(pts0, exata, 0.0, h)

    # ---- 6.5 instantes de saída
    if dir_saida:
        os.makedirs(dir_saida, exist_ok=True)
    passos_saida = set(np.linspace(0, nsteps, max(n_saidas, 1) + 1).round().astype(int))
    arq_f, arq_i, arq_fx, arq_ix, tempos = [], [], [], [], []

    def gravar(n, t, final=False):
        """Reconstrói a interface do campo atual e grava os arquivos."""
        rec(fp, nrx, nry, dr, Nx, Ny, dx, dy, EPS)
        pts, info = segmentos_interface(fp, nrx, nry, dr, Nx, Ny, dx, dy)
        fc = fp[1:-1, 1:-1]
        fat = fator_t(t)
        uc = 0.5 * (u0[1:, :] + u0[:-1, :]) * fat    # velocidade no centro
        vc = 0.5 * (v0[:, 1:] + v0[:, :-1]) * fat
        extras = {"erro_abs": np.abs(fc - f0)} if final else None
        # distância de cada segmento à interface exata, quando ela é conhecida
        # (zalesak: sempre; vortice: só em t = 0 e t = T)
        extras_i = None
        if exata.conhecida(t) and len(pts):
            _, seg_media, seg_max = erro_geometrico(pts, exata, t, h)
            extras_i = {"dist_media": seg_media, "dist_max": seg_max}
        k = len(tempos)
        nf, ni = f"f_{k:04d}", f"interface_{k:04d}"
        escrever_campo_vtk(os.path.join(dir_saida, nf + ".vtk"), fc, uc, vc, dx, dy, t, extras)
        escrever_linhas_vtk(os.path.join(dir_saida, ni + ".vtk"), pts, info, t, extras=extras_i)
        if xml:
            escrever_campo_vti(os.path.join(dir_saida, nf + ".vti"), fc, uc, vc, dx, dy, t, extras)
            escrever_linhas_vtp(os.path.join(dir_saida, ni + ".vtp"), pts, info, t, extras=extras_i)
        arq_f.append(nf + ".vtk"); arq_i.append(ni + ".vtk")
        arq_fx.append(nf + ".vti"); arq_ix.append(ni + ".vtp")
        tempos.append(t)

    if dir_saida:
        gravar(0, 0.0)

    if verbose:
        print(f"[{caso}/{getattr(rec, 'rotulo', metodo)}] N = {N}, dt = {dt:.4e}, "
              f"passos = {nsteps}, T = {T}, Numba = {'sim' if USANDO_NUMBA else 'não'}")

    t = 0.0
    t_cpu = time.time()
    for n in range(nsteps):
        # ---- passo 1: velocidade nas faces no meio do passo, t^{n+1/2}
        fat = fator_t(t + 0.5 * dt)
        u = u0 * fat
        v = v0 * fat

        # ---- passo 2: ordem alternada das varreduras (x-y, depois y-x)
        ordem = ("x", "y") if n % 2 == 0 else ("y", "x")

        # ---- passo 3: varreduras direcionais; a 1a é implícita e a 2a
        #      explícita no termo de divergente (ver cabeçalho, item 3c)
        for kv, direcao in enumerate(ordem):
            implicita = (kv == 0)
            # 3a: reconstrução ELVIRA a partir do f atual (f^n ou f~)
            rec(fp, nrx, nry, dr, Nx, Ny, dx, dy, EPS)
            # 3b-3d: fluxos geométricos, atualização com correção de
            #        divergente e limitação de f
            if direcao == "x":
                clip_total += varredura_x(fp, fnew, Gx, u, dt, dx, dy, Nx, Ny,
                                          nrx, nry, dr, EPS, implicita)
            else:
                clip_total += varredura_y(fp, fnew, Gy, v, dt, dx, dy, Nx, Ny,
                                          nrx, nry, dr, EPS, implicita)
            fp, fnew = fnew, fp          # troca de buffers (fantasmas seguem nulos)

        t = (n + 1) * dt

        # ---- passo 4: diagnósticos de massa e saídas
        massa = fp[1:-1, 1:-1].sum() * dx * dy
        historico.append((n + 1, t, massa, (massa - massa0) / massa0, clip_total * dx * dy))
        if dir_saida and (n + 1) in passos_saida:
            gravar(n + 1, t, final=(n + 1 == nsteps))
        if verbose and (n + 1) % max(1, nsteps // 10) == 0:
            print(f"   passo {n + 1:6d}/{nsteps}  t = {t:8.4f}  "
                  f"erro rel. massa = {(massa - massa0) / massa0:+.3e}")
    t_cpu = time.time() - t_cpu

    # ---- 6.6 métricas finais (a solução exata em t = T é a forma inicial)
    #      (a) normas do erro de volume, célula a célula
    ff = fp[1:-1, 1:-1]
    erro_L1, erro_L2, erro_Linf = normas_erro(ff - f0, dx, dy)
    #      (b) erro geométrico: interface PLIC final x interface exata em T
    rec(fp, nrx, nry, dr, Nx, Ny, dx, dy, EPS)
    ptsT, _ = segmentos_interface(fp, nrx, nry, dr, Nx, Ny, dx, dy)
    geo, _, _ = erro_geometrico(ptsT, exata, T, h)
    hist = np.array(historico)
    res = dict(caso=caso, metodo=metodo, N=N, dt=dt, passos=nsteps, T=T,
               erro_L1=erro_L1, erro_L2=erro_L2, erro_Linf=erro_Linf,
               erro_L1_rel=erro_L1 / massa0,
               geo_E1=geo["E1"], geo_E2=geo["E2"], geo_Einf=geo["Einf"],
               geo_Einf_num_exata=geo["Einf_num_exata"],
               geo_Einf_exata_num=geo["Einf_exata_num"],
               rec_E1=geo_rec["E1"], rec_E2=geo_rec["E2"], rec_Einf=geo_rec["Einf"],
               erro_massa_final=hist[-1, 3],
               erro_massa_max=np.abs(hist[:, 3]).max(),
               massa_clip=clip_total * dx * dy, tempo_cpu=t_cpu)

    if dir_saida:
        # séries temporais, contorno exato e histórico de massa
        escrever_series(os.path.join(dir_saida, "f.vtk.series"), arq_f, tempos)
        escrever_series(os.path.join(dir_saida, "interface.vtk.series"), arq_i, tempos)
        if xml:
            escrever_pvd(os.path.join(dir_saida, "f.pvd"), arq_fx, tempos)
            escrever_pvd(os.path.join(dir_saida, "interface.pvd"), arq_ix, tempos)
        escrever_linhas_vtk(os.path.join(dir_saida, "interface_exata.vtk"),
                            contorno_exato(caso), None, T, "Contorno exato", fechada=True)
        np.savetxt(os.path.join(dir_saida, "massa.csv"), hist, delimiter=",",
                   header="passo,t,massa,erro_rel_massa,massa_cortada_clip",
                   comments="", fmt=["%d", "%.8e", "%.14e", "%.6e", "%.6e"])

    if verbose:
        print(f"   erro em f:  L1 = {erro_L1:.4e} (relativo à massa: {erro_L1 / massa0:.4e}), "
              f"L2 = {erro_L2:.4e}, Linf = {erro_Linf:.4e}")
        print(f"   erro geométrico em T:  E1 = {geo['E1']:.4e}, E2 = {geo['E2']:.4e}, "
              f"Einf = {geo['Einf']:.4e}  (Einf/h = {geo['Einf'] / h:.2f})")
        print(f"   só reconstrução (t=0): E1 = {geo_rec['E1']:.4e}, E2 = {geo_rec['E2']:.4e}, "
              f"Einf = {geo_rec['Einf']:.4e}")
        print(f"   erro rel. massa final = {res['erro_massa_final']:+.3e}, "
              f"CPU = {t_cpu:.1f} s")
    return res


def normas_erro(e, dx, dy):
    """Normas discretas do erro e = f(T) - f_exata, com peso de área:
        L1   = sum |e_ij| dx dy                (Rider & Kothe, 1998)
        L2   = sqrt( sum e_ij^2 dx dy )
        Linf = max |e_ij|
    Observação: como f é uma função quase-característica, o erro fica
    concentrado nas ~P/h células da interface (P = perímetro). Se a posição
    da interface tem erro O(h^2), o erro em f nessas células é O(h), e daí
        L1 ~ h^2,   L2 ~ h^(3/2),   Linf ~ h,
    ou seja, as ordens observadas nas três normas são naturalmente
    diferentes (e menores nas formas com cantos, como o disco de Zalesak).
    """
    ae = np.abs(e)
    return (ae.sum() * dx * dy,
            math.sqrt((ae * ae).sum() * dx * dy),
            ae.max())


# ===========================================================================
# 7. ESTUDO DE CONVERGÊNCIA
# ===========================================================================

def estudo_convergencia(caso, Ns, cfl, T, dir_base, xml=True, n_saidas=20,
                        reconstrutor=None, metodo="elvira"):
    """Roda o caso em várias malhas (cada uma com n_saidas intervalos de
    saída VTK; n_saidas = 0 grava só os estados inicial e final) e calcula a
    ordem observada p = log(E_N / E_2N) / log(2)."""
    linhas = []
    sufixo = "" if metodo == "elvira" else f"_{metodo}"
    for N in Ns:
        r = simular(caso, N, cfl, T, n_saidas=n_saidas,
                    dir_saida=os.path.join(dir_base, f"{caso}_N{N}{sufixo}"), xml=xml,
                    reconstrutor=reconstrutor, metodo=metodo)
        linhas.append(r)
    def ordem(k, chave):
        # ordem observada entre a malha k-1 e a malha k
        if k == 0 or not (linhas[k][chave] > 0.0 and linhas[k - 1][chave] > 0.0):
            return float("nan")
        return (math.log(linhas[k - 1][chave] / linhas[k][chave])
                / math.log(linhas[k]["N"] / linhas[k - 1]["N"]))

    def imprimir(titulo, chaves, rotulos, com_massa):
        cab = f"{'N':>6}" + "".join(f" {r:>11} {'ordem':>6}" for r in rotulos)
        if com_massa:
            cab += f" {'erro massa':>11} {'passos':>7} {'CPU (s)':>8}"
        print(f"\n{titulo}\n{cab}")
        for k, r in enumerate(linhas):
            txt = f"{r['N']:6d}" + "".join(f" {r[c]:11.4e} {ordem(k, c):6.2f}" for c in chaves)
            if com_massa:
                txt += f" {r['erro_massa_final']:+11.3e} {r['passos']:7d} {r['tempo_cpu']:8.1f}"
            print(txt)

    # Tabela principal: erro de volume (L1 de f, padrão da literatura VOF) e
    # erros geométricos da interface em t = T.
    rot = getattr(reconstrutor, "rotulo", "ELVIRA")
    imprimir(f"Convergência - {caso} [{rot}]: erro em t = T",
             ("erro_L1", "geo_E1", "geo_E2", "geo_Einf"),
             ("L1(f)", "E1 (dist)", "E2 (dist)", "Einf(dist)"), True)
    # Erro geométrico só da reconstrução ELVIRA (t = 0, sem advecção).
    imprimir(f"Convergência - {caso} [{rot}]: só reconstrução (t = 0)",
             ("rec_E1", "rec_E2", "rec_Einf"),
             ("E1 (dist)", "E2 (dist)", "Einf(dist)"), False)

    # CSV com todas as métricas e ordens
    chaves = ("erro_L1", "erro_L2", "erro_Linf", "geo_E1", "geo_E2", "geo_Einf",
              "rec_E1", "rec_E2", "rec_Einf")
    tabela = []
    for k, r in enumerate(linhas):
        linha = [r["N"]]
        for c in chaves:
            linha += [r[c], ordem(k, c)]
        tabela.append(linha + [r["erro_massa_final"], r["passos"], r["tempo_cpu"]])
    cab = "N," + ",".join(f"{c},ordem_{c}" for c in chaves) + ",erro_rel_massa,passos,cpu_s"
    np.savetxt(os.path.join(dir_base, f"convergencia_{caso}{sufixo}.csv"), np.array(tabela),
               delimiter=",", header=cab, comments="",
               fmt=["%d"] + ["%.6e", "%.4f"] * len(chaves) + ["%.6e", "%d", "%.2f"])
    return linhas


# ===========================================================================
# 7b. COMPARAÇÃO ELVIRA x ML (mesmas métricas do estudo de convergência)
# ===========================================================================

# (chave em simular(), rótulo, formato)
METRICAS_COMPARACAO = (
    ("erro_L1", "L1(f)", "{:.4e}"),
    ("erro_L1_rel", "L1(f) / massa", "{:.4e}"),
    ("erro_L2", "L2(f)", "{:.4e}"),
    ("erro_Linf", "Linf(f)", "{:.4e}"),
    ("geo_E1", "E1 geom. (t=T)", "{:.4e}"),
    ("geo_E2", "E2 geom. (t=T)", "{:.4e}"),
    ("geo_Einf", "Einf geom. (t=T)", "{:.4e}"),
    ("rec_E1", "E1 reconstr. (t=0)", "{:.4e}"),
    ("rec_E2", "E2 reconstr. (t=0)", "{:.4e}"),
    ("rec_Einf", "Einf reconstr. (t=0)", "{:.4e}"),
    ("erro_massa_final", "erro rel. massa final", "{:+.3e}"),
    ("erro_massa_max", "erro rel. massa máx.", "{:.3e}"),
    ("massa_clip", "massa cortada (clip)", "{:.3e}"),
    ("tempo_cpu", "CPU (s)", "{:.1f}"),
)


def comparar_resultados(caso, N, resultados, rotulos, dir_base=None):
    """Tabela lado a lado: uma coluna por método + razão |ML| / |ELVIRA| para
    cada método ML (razão < 1: o ML tem erro menor). 'resultados' e 'rotulos'
    são dicionários indexados pelo nome do método ('elvira', 'ml_cnn', ...).
    Grava comparacao_<caso>_N<N>.csv em dir_base, se dado."""
    nomes = list(resultados)
    ref = "elvira" if "elvira" in resultados else nomes[0]
    outros = [n for n in nomes if n != ref]

    def razao(chave, n):
        a, b = abs(resultados[n][chave]), abs(resultados[ref][chave])
        return a / b if b > 0.0 else float("nan")

    larg = 24
    cab = f"{'métrica':<{larg}}" + "".join(f" {rotulos[n]:>14}" for n in nomes) \
        + "".join(f" {'|' + rotulos[n] + '|/|' + rotulos[ref] + '|':>20}" for n in outros)
    print(f"\nComparação - {caso}, N = {N}\n{cab}")
    linhas_csv = []
    for chave, rot, fmt in METRICAS_COMPARACAO:
        vals = [resultados[n][chave] for n in nomes]
        rz = [razao(chave, n) for n in outros]
        print(f"{rot:<{larg}}" + "".join(f" {fmt.format(v):>14}" for v in vals)
              + "".join(f" {r:20.3f}" for r in rz))
        linhas_csv.append([chave] + vals + rz)
    if dir_base:
        os.makedirs(dir_base, exist_ok=True)
        with open(os.path.join(dir_base, f"comparacao_{caso}_N{N}.csv"), "w", newline="") as arq:
            w = csv.writer(arq)
            w.writerow(["metrica"] + nomes + [f"razao_{n}_sobre_{ref}" for n in outros])
            w.writerows(linhas_csv)


# ===========================================================================
# 8. AUTOTESTE DO ELVIRA: interfaces retas devem ser reproduzidas exatamente
# ===========================================================================

def teste_elvira(n=2000, seed=1):
    """Gera retas aleatórias que cortam a célula central de um bloco 3x3,
    calcula as frações exatas e verifica se o ELVIRA recupera a normal."""
    rng = np.random.default_rng(seed)
    dx, dy = 1.0, 1.0 + rng.random()          # inclui células não quadradas
    pior = 0.0
    F = np.empty((3, 3))
    testados = 0
    while testados < n:
        th = rng.uniform(0, 2 * math.pi)
        nx, ny = math.cos(th), math.sin(th)
        fc = rng.uniform(0.02, 0.98)
        d = constante_reta(nx, ny, fc, dx, dy)
        for a in range(3):
            for b in range(3):
                F[a, b] = area_frac(nx, ny, d, (a - 1) * dx, (b - 1) * dy, dx, dy)
        # o ELVIRA só é exato se a reta atravessa o bloco "de lado a lado"
        # (as somas por coluna ou por linha medem a altura da interface)
        if not ((F[:, 0] > 1 - 1e-12).all() and (F[:, 2] < 1e-12).all()
                or (F[:, 2] > 1 - 1e-12).all() and (F[:, 0] < 1e-12).all()
                or (F[0, :] > 1 - 1e-12).all() and (F[2, :] < 1e-12).all()
                or (F[2, :] > 1 - 1e-12).all() and (F[0, :] < 1e-12).all()):
            continue
        ex, ey, ed = elvira_celula(F, dx, dy)
        pior = max(pior, math.hypot(ex - nx, ey - ny), abs(ed - d))
        testados += 1
    print(f"Teste ELVIRA: {n} retas aleatórias, maior erro (normal, d) = {pior:.2e}")
    return pior


# ===========================================================================
# 9. PROGRAMA PRINCIPAL
# ===========================================================================

def construir_reconstrutores(a):
    """Monta {nome: reconstrutor}: sempre 'elvira' e, se pedido, os modelos ML."""
    recs = {"elvira": ReconstrutorElvira()}
    if not (a.comparar or a.ml_calibrar):
        return recs
    dirs = {"cnn": a.ml_dir_cnn, "mlp": a.ml_dir_mlp}
    ckpts = {"cnn": a.ml_ckpt_cnn, "mlp": a.ml_ckpt_mlp}
    for tipo in a.ml:
        predizer, ckpt, epoca = carregar_modelo_ml(tipo, ckpts[tipo], dirs[tipo], a.ml_prefixo,
                                                   a.ml_indice, a.ml_device)
        rot = f"ML-{tipo.upper()}"
        print(f"{rot}: checkpoint {ckpt} (época {epoca})")
        if a.ml_transf is not None:
            k, m = a.ml_transf
            print(f"{rot}: orientação forçada (k={k}, m={m})")
        else:
            k, m, _ = calibrar_ml(predizer, rotulo=rot)
        recs[f"ml_{tipo}"] = ReconstrutorML(predizer, rot, k, m)
    return recs


def main():
    ap = argparse.ArgumentParser(description="VOF-ELVIRA com advecção geométrica "
                                 "direcional em malha MAC (Zalesak / single vortex), "
                                 "com opção de reconstrução por ML e comparação")
    ap.add_argument("--caso", choices=["zalesak", "vortice", "ambos"], default="zalesak")
    ap.add_argument("--N", type=int, default=64, help="células por direção")
    ap.add_argument("--cfl", type=float, default=0.5)
    ap.add_argument("--T", type=float, default=None,
                    help="período (zalesak: 1 volta, padrão 1; vortice: padrão 8)")
    ap.add_argument("--saidas", type=int, default=20,
                    help="número de intervalos de saída VTK (0 = só inicial e final); "
                         "vale também para --convergencia")
    ap.add_argument("--dir", default="resultados", help="diretório de saída")
    ap.add_argument("--sem-xml", action="store_true",
                    help="não gravar as cópias .vti/.vtp e os .pvd")
    ap.add_argument("--convergencia", action="store_true")
    ap.add_argument("--Ns", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--teste-elvira", action="store_true")

    g = ap.add_argument_group("reconstrução por ML")
    g.add_argument("--comparar", action="store_true",
                   help="roda ELVIRA e o(s) modelo(s) ML e imprime a comparação")
    g.add_argument("--ml", nargs="+", choices=["cnn", "mlp"], default=["cnn", "mlp"],
                   help="modelo(s) ML a usar (padrão: cnn e mlp)")
    g.add_argument("--ml-dir-cnn", default=CKPT_DIR_PADRAO["cnn"])
    g.add_argument("--ml-dir-mlp", default=CKPT_DIR_PADRAO["mlp"])
    g.add_argument("--ml-ckpt-cnn", default=None, help="arquivo .pth explícito (ignora o diretório)")
    g.add_argument("--ml-ckpt-mlp", default=None, help="arquivo .pth explícito (ignora o diretório)")
    g.add_argument("--ml-prefixo", default="checkpoint",
                   help="prefixo dos arquivos <prefixo>_epoch_NN.pth")
    g.add_argument("--ml-indice", type=int, default=79,
                   help="posição do checkpoint na lista ordenada por época "
                        "(padrão 79, como no hexbin_correlation_report.py; -1 = último)")
    g.add_argument("--ml-device", default="cpu", help="dispositivo do torch (cpu ou cuda)")
    g.add_argument("--ml-transf", type=int, nargs=2, metavar=("K", "M"), default=None,
                   help="força a orientação do bloco (K) e da normal (M), 0..7, "
                        "em vez de calibrar automaticamente")
    g.add_argument("--ml-calibrar", action="store_true",
                   help="só calibra a convenção de cada modelo e sai")
    a = ap.parse_args()

    if a.teste_elvira:
        teste_elvira()
        return
    recs = construir_reconstrutores(a)
    if a.ml_calibrar:
        return
    rotulos = {n: r.rotulo for n, r in recs.items()}
    if not a.comparar:                      # comportamento original: só ELVIRA
        recs = {"elvira": recs["elvira"]}

    casos = ["zalesak", "vortice"] if a.caso == "ambos" else [a.caso]
    for c in casos:
        res = {}
        for nome, rec in recs.items():
            suf = "" if nome == "elvira" else f"_{nome}"
            if a.convergencia:
                res[nome] = estudo_convergencia(c, a.Ns, a.cfl, a.T, a.dir, xml=not a.sem_xml,
                                                n_saidas=a.saidas, reconstrutor=rec, metodo=nome)
            else:
                res[nome] = simular(c, a.N, a.cfl, a.T, a.saidas,
                                    os.path.join(a.dir, f"{c}_N{a.N}{suf}"), xml=not a.sem_xml,
                                    reconstrutor=rec, metodo=nome)
        if a.comparar:
            if a.convergencia:
                for k, N in enumerate(a.Ns):
                    comparar_resultados(c, N, {n: res[n][k] for n in res}, rotulos, a.dir)
            else:
                comparar_resultados(c, a.N, res, rotulos, a.dir)


if __name__ == "__main__":
    main()