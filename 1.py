import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy import signal

# Physical constants
M = 0.05          # ball mass (kg)
G = 9.81          # gravity (m/s²)
K_mag = 5e-4      # magnet force constant (N·A⁻²·m²)
X0 = 0.010        # equilibrium gap (m)

# Equilibrium current (balances gravity at X0)
I0 = np.sqrt(M * G * X0**2 / K_mag)

# Linearised plant around (X0, I0)
# Transfer function: G(s) = b / (s² - a)
# where a = 2g/X0 (unstable pole), b = -2KI0/(MX0²)
a = 2 * G / X0                         # ~1962 → pole at s = +√a ≈ +44 rad/s
b = -2 * K_mag * I0 / (M * X0**2)

print(f"Equilibrium current I0 = {I0*1000:.2f} mA")
print(f"RHP pole location: s = +{np.sqrt(a):.1f} rad/s")


def maglev_ode(t, state, Kp, Ki, Kd, N, disturbance_fn):
    x, xdot, integral, filt_d, prev_err = state

    # Sensor noise
    noise = np.random.normal(0, 1e-5)
    x_meas = x + noise

    err = X0 - x_meas

    # Derivative with low-pass filter (coefficient N)
    dt = 1 / 1000
    d_raw = (err - prev_err) / dt
    new_filt_d = filt_d + dt * N * (d_raw - filt_d)

    # PID output (clamped)
    u = Kp * err + Ki * integral + Kd * new_filt_d
    I = np.clip(I0 + u, 0, I0 * 3)

    # Nonlinear physics
    F_mag = K_mag * I**2 / max(x, 1e-4)**2
    F_dist = disturbance_fn(t)
    acc = (F_mag - M * G + F_dist) / M

    return [xdot, acc, err, new_filt_d, err]

# Run one scenario
from scipy.integrate import solve_ivp

t_span = (0, 1.0)
t_eval = np.linspace(0, 1.0, 10000)
x_init = X0 * 1.3   # start 30% above setpoint

# No disturbance baseline
def no_dist(t): return 0.0

sol = solve_ivp(
    lambda t, y: maglev_ode(t, y, Kp=80, Ki=8, Kd=18, N=20, disturbance_fn=no_dist),
    t_span, [x_init, 0, 0, 0, X0 - x_init],
    t_eval=t_eval, max_step=0.001
)

plt.figure(figsize=(10, 4))
plt.plot(sol.t * 1000, sol.y[0] * 1000, label='Ball position (mm)')
plt.axhline(X0 * 1000, color='gray', linestyle='--', label='Setpoint')
plt.xlabel('Time (ms)'), plt.ylabel('Gap (mm)')
plt.title('Maglev PID – Step response'), plt.legend(), plt.grid(True)
plt.tight_layout(), plt.savefig('step_response.png', dpi=150), plt.show()


scenarios = {
    'Optimal':      dict(Kp=80,  Ki=8,  Kd=18, N=20),
    'Underdamped':  dict(Kp=120, Ki=5,  Kd=4,  N=20),
    'No Kd (Ki only)': dict(Kp=60, Ki=10, Kd=0, N=20),
    'Unstable':     dict(Kp=180, Ki=20, Kd=1,  N=20),
}

fig, ax = plt.subplots(figsize=(11, 5))
colors = ['#1D9E75', '#E28A1D', '#3266AD', '#E24B4A']

for (label, gains), color in zip(scenarios.items(), colors):
    try:
        sol = solve_ivp(
            lambda t, y, g=gains: maglev_ode(t, y, **g, disturbance_fn=no_dist),
            t_span, [x_init, 0, 0, 0, X0 - x_init],
            t_eval=t_eval, max_step=0.001, events=lambda t,y,*a: y[0]-0.035
        )
        pos = np.clip(sol.y[0], 0, 0.035) * 1000
        ax.plot(sol.t * 1000, pos, label=label, color=color, linewidth=1.8)
    except:
        pass

ax.axhline(X0 * 1000, color='black', linestyle='--', alpha=0.4, label='Setpoint (10 mm)')
ax.axhspan(0, 1, alpha=0.05, color='red', label='Ball hits magnet')
ax.axhspan(34, 35, alpha=0.05, color='red')
ax.set_xlabel('Time (ms)', fontsize=12)
ax.set_ylabel('Ball position (mm)', fontsize=12)
ax.set_title('PID Tuning Comparison — Magnetic Levitation', fontsize=13, fontweight='bold')
ax.legend(loc='upper right'), ax.grid(True, alpha=0.3)
ax.set_ylim(0, 25), ax.set_xlim(0, 600)
plt.tight_layout(), plt.savefig('tuning_comparison.png', dpi=150), plt.show()


def impulse_disturbance(t):
    # 0.5 N kick at t = 0.4 s for 20 ms
    return 0.5 if 0.4 < t < 0.42 else 0.0

sol_dist = solve_ivp(
    lambda t, y: maglev_ode(t, y, Kp=80, Ki=8, Kd=18, N=20,
                             disturbance_fn=impulse_disturbance),
    (0, 1.5), [x_init, 0, 0, 0, X0 - x_init],
    t_eval=np.linspace(0, 1.5, 15000), max_step=0.001
)

plt.figure(figsize=(10, 4))
plt.plot(sol_dist.t * 1000, sol_dist.y[0] * 1000, '#1D9E75', linewidth=2)
plt.axhline(X0 * 1000, color='gray', linestyle='--', alpha=0.5)
plt.axvspan(400, 420, color='red', alpha=0.1, label='Disturbance applied')
plt.xlabel('Time (ms)'), plt.ylabel('Gap (mm)')
plt.title('Disturbance Rejection — Poke the ball'), plt.legend(), plt.grid(True)
plt.tight_layout(), plt.savefig('disturbance_rejection.png', dpi=150), plt.show()


import control

# Linearised plant transfer function: b / (s^2 - a)
plant = control.tf([b], [1, 0, -a])

# PID gains
Kp, Ki, Kd, N = 80, 8, 18, 20

# Laplace variable
s = control.tf('s')

# PID with derivative filter
C = Kp + Ki/s + Kd * (N * s) / (s + N)

# Open-loop and closed-loop transfer functions
OL = C * plant
CL = control.feedback(OL, 1)

# Pole-zero map
plt.figure(figsize=(8, 6))
control.pzmap(CL, plot=True, title='Closed-loop pole-zero map')
plt.axvline(0, color='red', linestyle='--', alpha=0.3, label='Imaginary axis')
plt.fill_betweenx([-500, 500], 0, 500, alpha=0.05, color='red', label='Unstable region')
plt.xlim(-200, 50)
plt.ylim(-300, 300)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('pole_zero_map.png', dpi=150)
plt.show()


