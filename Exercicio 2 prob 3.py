import numpy as np
import matplotlib.pyplot as plt

# Potencial e Força
def force(q):
    return -(q + q**3)

def energy(q, p):
    return 0.5 * p**2 + 0.5 * q**2 + 0.25 * q**4

# Integradores
def step_euler(q, p, dt):
    q_new = q + p * dt
    p_new = p + force(q) * dt
    return q_new, p_new

def step_rk4(q, p, dt):
    def derivs(state):
        dq = state[1]
        dp = force(state[0])
        return np.array([dq, dp])
    
    state = np.array([q, p])
    k1 = dt * derivs(state)
    k2 = dt * derivs(state + 0.5 * k1)
    k3 = dt * derivs(state + 0.5 * k2)
    k4 = dt * derivs(state + k3)
    new_state = state + (k1 + 2*k2 + 2*k3 + k4) / 6
    return new_state[0], new_state[1]

def step_leapfrog(q, p, dt):
    p_half = p + 0.5 * dt * force(q)
    q_new = q + dt * p_half
    p_new = p_half + 0.5 * dt * force(q_new)
    return q_new, p_new

# Simulação de Reversibilidade
def test_reversibility(method, q0, p0, dt, steps):
    q, p = q0, p0
    # Avança no tempo
    for _ in range(steps):
        q, p = method(q, p, dt)
    
    # Inverte momento
    p = -p
    
    # Retrocede no tempo
    for _ in range(steps):
        q, p = method(q, p, dt)
    
    # Inverte novamente para comparar com q0, p0
    return np.sqrt((q - q0)**2 + (-p - p0)**2)

# Parâmetros
dt = 0.05
steps = 200
q0, p0 = 1.0, 0.0

methods = {
    "Euler": step_euler,
    "RK4": step_rk4,
    "Leapfrog": step_leapfrog
}

print("Erro de Reversibilidade após 200 passos:")
for name, func in methods.items():
    err = test_reversibility(func, q0, p0, dt, steps)
    print(f"{name}: {err:.2e}")

# Gerar dados para gráfico de energia
t_axis = np.arange(steps) * dt
results = {name: [] for name in methods}

for name, func in methods.items():
    q, p = q0, p0
    E0 = energy(q, p)
    for _ in range(steps):
        results[name].append(abs(energy(q, p) - E0))
        q, p = func(q, p, dt)

# Plot
plt.figure(figsize=(10, 6))
for name, errs in results.items():
    plt.plot(t_axis, errs, label=name)
plt.yscale('log')
plt.xlabel('Tempo')
plt.ylabel('|E - E0|')
plt.title('Deriva de Energia por Integrador')
plt.legend()
plt.grid(True, which="both", ls="-")
plt.show()