import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# 1. DADOS: TERL --- Holdout Arthropoda (28 Classes)
# ==============================================================================
classes_arthropoda = [
    'R1', 'CACTA', 'HELITRON', 'L1', 'HAT', 'I', 'TRNA', 'GYPSY', 'CR1', 'LINE',
    'KOLOBOK', 'LTR', 'ACADEM-1', 'DIRS', 'COPIA', 'TC1MARINER', 'LARD', 'RTE',
    'MERLIN', 'PIFHARBINGER', 'MULE', 'P', 'BELPAO', 'PLE', 'ERV', 'PIGGYBAC',
    'TIR', 'SINE'
]

cm_arthropoda_str = """
0 3 49 224 3 66 0 508 293 78 0 0 0 141 70 136 14 852 0 3 2 0 3 0 9 0 6 0
0 0 17 3 11 0 0 2 1 0 0 0 0 0 0 12 4 1 0 2 0 0 0 0 0 0 7 1
0 10 159 14 64 0 0 45 14 2 0 0 0 0 12 32 31 8 0 7 4 0 0 0 1 0 40 0
0 0 2 8 0 1 0 4 13 2 0 0 0 0 2 3 2 11 0 1 0 0 0 0 0 0 2 0
0 3 77 9 330 0 0 5 12 1 0 0 0 0 3 86 3 10 0 4 1 0 0 0 1 0 49 1
0 3 77 502 11 38 0 272 554 83 0 0 0 127 74 80 29 542 0 8 0 0 0 0 4 0 7 0
0 0 0 0 10 0 8 4 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 10 11
0 23 156 73 29 1 0 1856 91 14 0 0 0 42 175 30 267 108 0 8 8 0 6 0 48 0 9 0
0 7 284 253 43 2 0 111 5008 23 0 0 0 66 125 130 92 466 0 43 5 0 0 0 0 0 38 0
0 2 78 136 10 1 0 135 279 58 0 0 0 12 10 46 39 297 0 4 0 0 0 0 0 0 11 0
0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 1 6 0 1 0 0 31 5 0 0 0 0 0 3 2 3 2 0 0 1 0 0 0 0 0 0 0
0 2 8 3 12 0 0 1 2 0 0 0 0 0 0 6 0 2 0 3 0 0 0 0 0 0 10 0
0 1 22 13 2 0 0 39 14 7 0 0 0 24 2 3 1 12 0 0 0 0 0 0 0 0 0 0
0 2 21 6 1 0 0 57 8 1 0 0 0 0 480 11 25 13 0 0 0 0 1 0 10 0 0 0
0 1 159 24 166 0 0 32 24 3 0 0 0 0 15 1554 7 12 0 23 3 0 0 0 2 0 75 1
0 5 33 1 2 0 0 27 2 2 0 0 0 0 11 1 50 3 0 4 1 0 0 0 1 0 0 0
0 6 62 250 11 2 0 52 242 17 0 0 0 7 48 80 5 1433 0 14 1 0 0 0 1 0 6 0
0 0 1 0 0 0 0 0 0 0 0 0 0 0 1 5 0 0 0 0 0 0 0 0 0 0 0 0
0 5 39 2 13 0 0 4 5 0 0 0 0 0 3 19 4 5 0 61 2 0 0 0 0 0 13 0
0 1 16 3 10 0 0 4 3 1 0 0 0 0 0 22 0 2 0 2 0 0 0 0 0 0 1 0
0 2 23 6 27 0 0 7 7 0 0 0 0 0 2 4 7 5 0 4 0 0 0 0 0 0 5 0
0 21 245 11 14 2 0 642 21 5 0 0 0 4 73 12 76 16 0 8 2 0 72 0 7 0 1 0
0 0 0 7 2 0 0 10 3 1 0 0 0 0 0 1 1 4 0 0 0 0 0 0 0 0 16 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0
0 0 28 1 43 0 0 3 3 0 0 0 0 0 2 25 1 3 0 1 2 0 0 0 0 0 10 0
0 0 19 3 26 0 0 9 5 1 0 0 0 0 5 18 6 3 0 7 0 0 0 0 1 0 34 0
0 0 0 0 12 0 12 7 0 0 0 0 0 0 0 4 0 0 0 0 0 0 0 0 3 0 9 11
"""

cm_arthropoda = np.fromstring(cm_arthropoda_str, sep=' ', dtype=int).reshape(28, 28)

# ==============================================================================
# 2. DADOS: TERL --- PanTEon Completo (30 Classes)
# ==============================================================================
classes_panteon = [
    'R1', 'CACTA', 'HELITRON', 'L1', 'HAT', 'I', 'TRNA', 'GYPSY', 'CR1', 'LINE',
    'KOLOBOK', 'LTR', 'ACADEM-1', 'DIRS', 'COPIA', 'TC1MARINER', 'LARD', 'RTE',
    'MERLIN', 'PIFHARBINGER', 'MULE', 'CRYPTON', 'P', 'BELPAO', 'PLE', 'ERV',
    'ALU', 'PIGGYBAC', 'TIR', 'SINE'
]

cm_panteon_str = """
120 0 0 34 2 20 0 32 17 0 0 0 0 5 0 12 0 7 0 1 1 0 0 0 0 4 0 0 0 0
0 114 26 0 7 0 0 36 1 0 0 0 0 1 4 5 3 3 0 2 22 0 0 1 0 0 0 0 10 0
0 4 181 12 42 0 1 168 7 1 0 0 0 1 25 20 2 3 0 2 5 0 0 2 0 2 0 0 30 0
10 0 21 2026 5 11 0 159 57 0 0 0 0 12 24 11 3 9 0 1 0 0 0 0 0 30 0 0 3 0
0 1 15 1 850 0 0 47 5 0 0 0 0 0 3 50 1 0 0 3 11 0 0 0 0 3 0 0 75 0
11 0 8 49 4 160 0 28 65 4 0 0 0 5 4 10 0 6 0 0 0 0 0 0 0 5 0 0 0 0
0 0 0 0 4 0 97 2 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 19 2 0 6 0
3 1 32 62 30 2 0 3885 15 0 0 0 0 7 113 22 15 5 0 0 1 0 0 3 0 101 0 0 100 0
1 0 23 47 11 15 0 76 2150 2 0 0 0 4 17 24 0 19 0 3 1 0 0 0 0 15 0 0 4 0
7 0 16 64 7 23 0 92 63 11 0 0 0 7 5 7 2 24 0 0 0 0 0 0 0 4 0 0 2 0
0 0 2 0 1 0 0 2 1 0 0 0 0 0 0 4 0 0 0 0 0 0 0 0 0 0 0 0 5 0
1 0 1 1 8 0 5 33 2 0 0 0 0 0 6 7 0 1 0 0 0 0 0 0 0 66 0 0 19 0
0 1 2 0 2 0 0 4 1 0 0 0 0 0 0 1 0 0 0 0 1 0 0 3 0 0 0 0 2 0
2 0 2 12 1 4 0 64 8 4 0 0 0 173 7 5 0 2 0 0 0 0 0 0 0 7 0 0 2 0
0 0 26 31 8 0 0 353 10 1 0 0 0 3 4527 17 30 3 0 1 0 0 0 1 0 18 0 0 56 0
0 0 21 6 74 1 1 31 13 0 0 0 0 0 12 821 0 1 0 5 10 0 0 0 0 8 0 0 69 0
0 0 11 8 4 0 0 196 2 0 0 0 0 0 40 0 175 0 0 2 0 0 0 0 0 21 0 0 0 0
9 0 17 47 7 12 0 53 100 4 0 0 0 10 13 16 2 344 0 0 4 0 0 0 0 7 0 0 1 0
0 0 2 0 1 0 0 0 0 0 0 0 0 0 0 3 0 0 0 0 1 0 0 0 0 0 0 0 7 0
0 0 11 0 35 0 2 52 1 0 0 0 0 2 12 21 0 0 0 73 23 0 0 0 0 10 0 0 60 0
0 9 10 3 27 1 0 37 3 0 0 0 0 0 8 11 0 0 0 12 103 0 0 1 0 1 0 0 5 0
0 0 0 0 3 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 1 0 0 6 0
0 0 5 3 5 0 0 8 3 0 0 0 0 0 3 1 0 0 0 0 0 0 0 0 0 0 0 0 6 0
0 0 10 1 1 0 0 115 3 1 0 0 0 1 4 2 0 0 0 0 0 0 0 58 0 3 0 0 0 0
0 0 2 4 5 1 0 5 7 1 0 0 0 2 1 0 1 0 0 0 0 0 0 0 0 1 0 0 4 0
0 0 0 14 15 0 5 106 13 0 0 0 0 2 7 5 1 0 0 0 1 0 0 0 0 1336 0 0 12 0
0 0 0 0 0 0 3 2 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 73 0 0 0
1 0 7 0 11 0 0 6 1 0 0 0 0 0 2 8 0 0 0 0 1 0 0 0 0 1 0 0 7 0
0 4 22 2 114 1 3 57 3 0 0 0 0 1 31 75 0 0 0 5 15 0 0 0 0 24 1 0 250 0
0 0 0 0 15 0 67 7 0 0 0 0 0 0 2 1 0 1 0 0 0 0 0 0 0 17 6 0 36 0
"""
cm_panteon = np.fromstring(cm_panteon_str, sep=' ', dtype=int).reshape(30, 30)

# ==============================================================================
# 3. FUNÇÃO DE PLOTAGEM APRIMORADA
# ==============================================================================
def plot_confusion_matrix(cm, classes, title, output_filename):
    plt.figure(figsize=(16, 14))
    
    # Criar uma máscara para ocultar as células com valor 0 (fundo branco/limpo)
    mask = cm == 0
    
    # Plotar o heatmap
    # Usamos o 'vmax' ligeiramente ajustado e 'fmt="d"' para imprimir inteiros
    ax = sns.heatmap(
        cm,
        mask=mask,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=0.5,
        linecolor='lightgray',
        xticklabels=classes,
        yticklabels=classes,
        annot_kws={"size": 9}
    )

    # Configurar títulos e rótulos
    plt.title(title, fontsize=18, pad=20, weight='bold')
    plt.ylabel('Classe Real', fontsize=14, weight='bold')
    plt.xlabel('Classe Predita', fontsize=14, weight='bold')
    
    # Ajustar os ticks para não sobreporem
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    
    # Layout apertado para não cortar labels
    plt.tight_layout()
    
    # Guardar a imagem
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"Imagem gerada com sucesso: {output_filename}")
    plt.close()

# ==============================================================================
# 4. EXECUTAR A GERAÇÃO
# ==============================================================================
if __name__ == "__main__":
    print("A gerar a matriz de confusão para o Holdout Arthropoda...")
    plot_confusion_matrix(
        cm=cm_arthropoda,
        classes=classes_arthropoda,
        title="Matriz de Confusão: TERL em Holdout Arthropoda (N=24.126)",
        output_filename="matriz_confusao_terl_holdout_arthropoda.png"
    )

    print("\nA gerar a matriz de confusão para o PanTEon Completo...")
    plot_confusion_matrix(
        cm=cm_panteon,
        classes=classes_panteon,
        title="Matriz de Confusão: TERL no PanTEon Completo 90/10 (N=23.043)",
        output_filename="matriz_confusao_terl_panteon_completo.png"
    )
    
    print("\nConcluído! Pode compilar o seu documento LaTeX.")