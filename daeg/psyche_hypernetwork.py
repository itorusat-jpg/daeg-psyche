import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

@dataclass
class PsycheConfig:
    """Конфигурация модели психики."""
    dim: int = 10                # размерность состояния
    dt: float = 0.1              # шаг времени
    omega: float = 0.5           # частота базового осциллятора
    gamma: float = 1.0           # нелинейность
    eta: float = 0.05            # скорость обновления памяти
    tau_memory: float = 10.0     # постоянная памяти
    rho: float = 0.1             # резонанс
    lambda_res: float = 0.5      # возврат к опоре
    sigma: float = 0.8           # ширина ядра
    noise_scale: float = 0.02    # шум

class PsycheHypernetwork:
    """
    Реализация психики как гиперсети с сознанием, ощущениями и мыслями.
    """

    def __init__(self, config: PsycheConfig):
        self.cfg = config
        self.dim = config.dim

        # Состояние (когнитивное, эмоциональное, телесное)
        self.state = np.random.randn(self.dim) * 0.1
        self.state = np.clip(self.state, -1, 1)

        # Память (оператор)
        self.memory = deque(maxlen=100)
        self.memory.append(self.state.copy())

        # Опорное состояние
        self.ref_state = self.state.copy()

        # История
        self.history = []
        self.consciousness_history = []
        self.emotion_history = []

        # Счётчик шагов
        self.step_count = 0

    def _compute_hamiltonian(self) -> np.ndarray:
        """Эффективный гамильтониан."""
        s = self.state
        # Гармонический потенциал
        H0 = 0.5 * np.sum(np.gradient(s) ** 2) + 0.5 * self.cfg.omega ** 2 * np.sum(s ** 2)
        # Нелинейность (самовзаимодействие)
        V = self.cfg.gamma * np.sum(s ** 3)
        return H0 + V

    def _compute_emotion(self) -> Dict[str, float]:
        """Вычисление эмоциональных параметров."""
        s = self.state
        # Валентность: скалярное произведение с "центром приятного"
        valence = np.tanh(np.dot(s, np.ones_like(s)) / self.dim)
        # Возбуждение: норма состояния
        arousal = np.linalg.norm(s) / np.sqrt(self.dim)
        # Драйв: степень отклонения от равновесия
        drive = np.tanh(np.linalg.norm(s - self.ref_state))
        return {
            "valence": float(valence),
            "arousal": float(arousal),
            "drive": float(drive)
        }

    def _compute_consciousness(self) -> float:
        """Сознание как выделенность состояния из фона."""
        norm_sq = np.linalg.norm(self.state) ** 2
        return float(norm_sq - 1.0)

    def _compute_resonance(self) -> np.ndarray:
        """Резонансный возврат к опоре."""
        diff = self.ref_state - self.state
        dist_sq = np.linalg.norm(self.state - self.ref_state) ** 2
        kernel = np.exp(-dist_sq / (2 * self.cfg.sigma ** 2))
        return self.cfg.rho * self.cfg.lambda_res * kernel * diff

    def step(self, stimulus: Optional[np.ndarray] = None) -> Dict:
        """
        Один шаг эволюции психики.
        stimulus: внешний сигнал (размерность dim или None).
        """
        self.step_count += 1

        # === 1. Внешний сигнал ===
        if stimulus is not None:
            # Ощущение: проекция сигнала на состояние
            signal_proj = np.dot(stimulus, self.state)
            feeling = signal_proj * np.exp(1j * np.linalg.norm(self.state))
            # Добавляем в состояние
            self.state += self.cfg.dt * 0.5 * np.real(feeling) * stimulus / (self.dim + 1e-8)

        # === 2. Гамильтониан и эволюция ===
        H_eff = self._compute_hamiltonian()
        # Простейшая эволюция: сдвиг вдоль градиента + шум
        gradient = np.gradient(self.state)
        noise = np.random.randn(self.dim) * self.cfg.noise_scale
        self.state += self.cfg.dt * (gradient + noise)

        # === 3. Резонанс ===
        self.state += self.cfg.dt * self._compute_resonance()

        # === 4. Ограничение ===
        self.state = np.clip(self.state, -2, 2)

        # === 5. Эмоция ===
        emotion = self._compute_emotion()
        self.emotion_history.append(emotion)

        # === 6. Сознание ===
        consciousness = self._compute_consciousness()
        self.consciousness_history.append(consciousness)

        # === 7. Память ===
        self.memory.append(self.state.copy())
        # Обновление опоры через экспоненциальное сглаживание
        alpha = self.cfg.eta
        self.ref_state = (1 - alpha) * self.ref_state + alpha * self.state

        # === 8. Мысль (интерференция состояния и памяти) ===
        if len(self.memory) > 10:
            # Свёртка с памятью
            mem_array = np.array(self.memory)[-10:]
            memory_avg = np.mean(mem_array, axis=0)
            thought = self.state * memory_avg
        else:
            thought = self.state.copy()

        # === 9. Сохранение истории ===
        self.history.append({
            'state': self.state.copy(),
            'thought': thought,
            'consciousness': consciousness,
            'emotion': emotion,
            'memory_depth': len(self.memory)
        })

        return {
            'state': self.state.copy(),
            'thought': thought,
            'consciousness': consciousness,
            'emotion': emotion,
            'memory_depth': len(self.memory),
            'step': self.step_count
        }

    def get_summary(self) -> str:
        """Краткий отчёт о состоянии."""
        e = self.emotion_history[-1] if self.emotion_history else {}
        cons = self.consciousness_history[-1] if self.consciousness_history else 0.0
        summary = f"""
=== Состояние психики (шаг {self.step_count}) ===
Состояние (норма): {np.linalg.norm(self.state):.4f}
Сознание: {cons:.4f}
Эмоция: валентность {e.get('valence', 0):.2f}, возбуждение {e.get('arousal', 0):.2f}, драйв {e.get('drive', 0):.2f}
Глубина памяти: {len(self.memory)}
Резонансная сила: {np.linalg.norm(self.cfg.dt * self._compute_resonance()):.4f}
"""
        return summary


# =====================================================================
# ДЕМОНСТРАЦИЯ
# =====================================================================

if __name__ == "__main__":
    config = PsycheConfig(dim=8)
    psyche = PsycheHypernetwork(config)

    # Длительная симуляция с разными стимулами
    for i in range(200):
        if i % 30 < 10:
            # Сигнал: когнитивно-эмоциональный
            stimulus = np.random.randn(8) * 0.5
            stimulus[0:3] *= 2.0  # усиление первых компонент
        elif i % 30 < 20:
            # Сигнал: телесно-энергетический
            stimulus = np.random.randn(8) * 0.3
            stimulus[5:8] *= 1.5
        else:
            # Фоновый шум (внутренняя активность)
            stimulus = None

        result = psyche.step(stimulus)

        if i % 20 == 0:
            print(psyche.get_summary())

    # Визуализация
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    # Сознание
    axes[0].plot(psyche.consciousness_history, label='Сознание', color='blue')
    axes[0].set_title('Динамика сознания')
    axes[0].axhline(y=0, color='black', linestyle='--', linewidth=0.5)
    axes[0].legend()

    # Эмоции
    valence = [e['valence'] for e in psyche.emotion_history]
    arousal = [e['arousal'] for e in psyche.emotion_history]
    axes[1].plot(valence, label='Валентность', color='green')
    axes[1].plot(arousal, label='Возбуждение', color='red')
    axes[1].set_title('Эмоциональные параметры')
    axes[1].legend()

    # Состояние (среднее и размах)
    states = np.array([h['state'] for h in psyche.history])
    mean_state = np.mean(states, axis=1)
    axes[2].plot(mean_state, label='Среднее состояние', color='purple')
    axes[2].plot(np.std(states, axis=1), label='Стандартное отклонение', color='orange')
    axes[2].set_title('Разнообразие состояния')
    axes[2].legend()

    plt.tight_layout()
    plt.show()