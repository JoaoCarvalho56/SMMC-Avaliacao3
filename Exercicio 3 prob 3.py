import numpy as np
import matplotlib.pyplot as plt


# Potencial e Hamiltoniano

def V(q):
    return 0.5 * q**2 + 0.25 * q**4

def force(q):
    return -(q + q**3)

def kinetic(p):
    return 0.5 * p**2

def H(q, p):
    return V(q) + kinetic(p)


# Integrador Leapfrog

def leapfrog(q, p, dt, L):

    p = p + 0.5 * dt * force(q)

    for i in range(L):

        q = q + dt * p

        if i != L - 1:
            p = p + dt * force(q)

    p = p + 0.5 * dt * force(q)

    return q, p


# HMC

def run_hmc(n_samples, dt, L, q0):

    q = q0

    samples_q = []
    samples_p = []

    accepted = 0

    for _ in range(n_samples):

        # Momento aleatório
        p0 = np.random.normal()

        # Energia inicial
        H_initial = H(q, p0)

        # Dinâmica Hamiltoniana
        q_new, p_new = leapfrog(q, p0, dt, L)

        # Energia final
        H_final = H(q_new, p_new)

        delta_H = H_final - H_initial

        # Passo Metropolis
        if np.log(np.random.rand()) < -delta_H:

            q = q_new
            p = p_new

            accepted += 1

        else:

            p = p0

        samples_q.append(q)
        samples_p.append(p)

    acc_rate = accepted / n_samples

    return np.array(samples_q), np.array(samples_p), acc_rate


# Autocorrelação

def autocorrelation(x, max_lag):

    x = x - np.mean(x)

    result = np.correlate(x, x, mode='full')
    result = result[result.size // 2:]

    result /= result[0]

    return result[:max_lag]


# Simulação
n_samples = 100000
burn_in = 10000

dt = 0.1
L = 15

q_chain, p_chain, acc_rate = run_hmc(
    n_samples=n_samples,
    dt=dt,
    L=L,
    q0=0.0
)

# Burn-in
q = q_chain[burn_in:]
p = p_chain[burn_in:]

# ==========================================# Observáveis

mean_K = np.mean(kinetic(p))
mean_abs_q = np.mean(np.abs(q))

print("========== RESULTADOS HMC ==========")
print(f"Taxa de aceitação = {100*acc_rate:.2f}%")
print(f"<K> = {mean_K:.5f}")
print(f"<|q|> = {mean_abs_q:.5f}")


# Gráficos

# Trace plot
plt.figure(figsize=(10,4))
plt.plot(q[:3000])
plt.xlabel("Passo Monte Carlo")
plt.ylabel("q")
plt.title("Trace Plot da Cadeia HMC")
plt.grid()
plt.show()

# Histograma q
plt.figure(figsize=(7,5))
plt.hist(q, bins=80, density=True)
plt.xlabel("q")
plt.ylabel("P(q)")
plt.title("Distribuição de Posições")
plt.grid()
plt.show()

# Histograma p
plt.figure(figsize=(7,5))
plt.hist(p, bins=80, density=True)
plt.xlabel("p")
plt.ylabel("P(p)")
plt.title("Distribuição de Momentos")
plt.grid()
plt.show()

# Autocorrelação
acf = autocorrelation(q, 200)

plt.figure(figsize=(8,5))
plt.plot(acf)
plt.xlabel("Lag")
plt.ylabel("Autocorrelação")
plt.title("Autocorrelação da Cadeia")
plt.grid()
plt.show()