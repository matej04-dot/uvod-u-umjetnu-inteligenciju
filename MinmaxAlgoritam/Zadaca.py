"""
Križić-Kružić igra s Minimax algoritmom
Igrač (X) igra protiv računala (O) koje koristi minimax algoritam za optimalne poteze
"""

import math
import tkinter as tk
from tkinter import messagebox

# Konstante za igrače
HUMAN = 'X'
COMPUTER = 'O'
EMPTY = ' '


# ===== LOGIKA IGRE =====

def initialize_board():
    """Kreira praznu 3x3 tablu"""
    return [[EMPTY] * 3 for _ in range(3)]


def check_winner(board, player):
    """Provjerava je li igrač pobijedio"""
    # Provjera redova i kolona
    for i in range(3):
        if all(board[i][j] == player for j in range(3)):  # Red
            return True
        if all(board[j][i] == player for j in range(3)):  # Kolona
            return True

    # Provjera dijagonala
    if all(board[i][i] == player for i in range(3)):  # Glavna dijagonala
        return True
    if all(board[i][2-i] == player for i in range(3)):  # Sporedna dijagonala
        return True

    return False


def is_board_full(board):
    """Provjerava je li tabla popunjena"""
    return all(cell != EMPTY for row in board for cell in row)


def get_empty_cells(board):
    """Vraća listu svih praznih polja"""
    return [(i, j) for i in range(3) for j in range(3) if board[i][j] == EMPTY]


# ===== MINIMAX ALGORITAM =====

def evaluate(board):
    """Evaluira stanje table: +10 za pobjedu računala, -10 za pobjedu igrača, 0 za neriješeno"""
    if check_winner(board, COMPUTER):
        return 10
    if check_winner(board, HUMAN):
        return -10
    return 0


def minimax(board, depth, is_maximizing):
    """
    Minimax algoritam za pronalaženje najboljeg poteza
    - Maksimizira vrijednost za računalo
    - Minimizira vrijednost za igrača
    - Dubina se koristi za preferirane brže pobjede
    """
    score = evaluate(board)

    # Bazni slučajevi
    if score == 10:
        return score - depth  # Brža pobjeda je bolja
    if score == -10:
        return score + depth  # Sporiji poraz je bolji
    if is_board_full(board):
        return 0

    # Maksimiziranje (potez računala)
    if is_maximizing:
        best_score = -math.inf
        for i, j in get_empty_cells(board):
            board[i][j] = COMPUTER
            score = minimax(board, depth + 1, False)
            board[i][j] = EMPTY
            best_score = max(best_score, score)
        return best_score

    # Minimiziranje (potez igrača)
    else:
        best_score = math.inf
        for i, j in get_empty_cells(board):
            board[i][j] = HUMAN
            score = minimax(board, depth + 1, True)
            board[i][j] = EMPTY
            best_score = min(best_score, score)
        return best_score


def find_best_move(board):
    """Pronalazi najbolji potez za računalo koristeći minimax"""
    best_score = -math.inf
    best_move = None

    for i, j in get_empty_cells(board):
        board[i][j] = COMPUTER
        score = minimax(board, 0, False)
        board[i][j] = EMPTY

        if score > best_score:
            best_score = score
            best_move = (i, j)

    return best_move


# ===== GRAFIČKO SUČELJE =====

class TicTacToeGUI:
    """Klasa za grafičko sučelje igre"""

    def __init__(self, root):
        self.root = root
        self.root.title("Križić-Kružić")
        self.board = initialize_board()
        self.buttons = []
        self.game_active = True

        # Naslovi
        tk.Label(root, text="KRIŽIĆ-KRUŽIĆ", font=("Arial", 16, "bold")).pack(pady=5)
        tk.Label(root, text="Vi ste X | Računalo je O").pack()

        # Tabla 3x3
        board_frame = tk.Frame(root)
        board_frame.pack(pady=10)

        for i in range(3):
            row_buttons = []
            for j in range(3):
                btn = tk.Button(board_frame, text=" ", font=("Arial", 20),
                              width=6, height=3,
                              command=lambda r=i, c=j: self.on_button_click(r, c))
                btn.grid(row=i, column=j, padx=2, pady=2)
                row_buttons.append(btn)
            self.buttons.append(row_buttons)

        # Kontrolni gumbi
        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=5)
        tk.Button(btn_frame, text="Nova Igra", command=self.reset_game).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Izlaz", command=root.quit).pack(side=tk.LEFT, padx=5)

    def on_button_click(self, row, col):
        """Obrađuje klik igrača na polje"""
        if not self.game_active or self.board[row][col] != EMPTY:
            return

        # Potez igrača
        self.board[row][col] = HUMAN
        self.buttons[row][col].config(text=HUMAN, state=tk.DISABLED)

        # Provjera pobjede igrača
        if check_winner(self.board, HUMAN):
            self.game_active = False
            messagebox.showinfo("Pobjeda!", "Čestitamo! Pobijedili ste!")
            return

        # Provjera neriješenog rezultata
        if is_board_full(self.board):
            self.game_active = False
            messagebox.showinfo("Neriješeno", "Igra je neriješena!")
            return

        # Potez računala nakon kratke odgode
        self.root.after(300, self.computer_turn)

    def computer_turn(self):
        """Izvršava potez računala koristeći minimax"""
        if not self.game_active:
            return

        move = find_best_move(self.board)
        if move:
            row, col = move
            self.board[row][col] = COMPUTER
            self.buttons[row][col].config(text=COMPUTER, state=tk.DISABLED)

            # Provjera pobjede računala
            if check_winner(self.board, COMPUTER):
                self.game_active = False
                messagebox.showinfo("Poraz", "Računalo je pobijedilo!")
                return

            # Provjera neriješenog rezultata
            if is_board_full(self.board):
                self.game_active = False
                messagebox.showinfo("Neriješeno", "Igra je neriješena!")

    def reset_game(self):
        """Resetira igru na početno stanje"""
        self.board = initialize_board()
        self.game_active = True
        for i in range(3):
            for j in range(3):
                self.buttons[i][j].config(text=" ", state=tk.NORMAL)


# ===== POKRETANJE PROGRAMA =====

if __name__ == "__main__":
    root = tk.Tk()
    TicTacToeGUI(root)
    root.mainloop()

