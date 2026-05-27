import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# Parâmetros do sistema
omega = 1.0
alpha = 0.01

def hamiltonian_derivs(t, y):
    q, p = y
    dqdt = p
    dpdt = - (omega**2 * q + 0.04 * q**3)
    return [dqdt, dpdt]

# Condições iniciais: q0=1.0, p0=0.0
y0 = [1.0, 0.0]
t_span = (0, 50)
t_eval = np.linspace(0, 50, 1000)

# Integração numérica
sol = solve_ivp(hamiltonian_derivs, t_span, y0, t_eval=t_eval, rtol=1e-9)

# Cálculo da energia para verificar conservação
E = 0.5 * sol.y[1]**2 + 0.5 * omega**2 * sol.y[0]**2 + alpha * sol.y[0]**4

# Plot do Espaço de Fase
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(sol.y[0], sol.y[1], 'b-')
plt.title("Espaço de Fase: Oscilador Não-Linear")
plt.xlabel("q (Posição)")
plt.ylabel("p (Momento)")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(sol.t, E, 'r-')
plt.title("Conservação da Energia")
plt.xlabel("Tempo")
plt.ylabel("Energia H(q, p)")
plt.ylim(min(E)-0.01, max(E)+0.01)
plt.grid(True)

plt.tight_layout()
plt.show()