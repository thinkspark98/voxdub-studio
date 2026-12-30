pyannote = [
    (0.22, 0.66), (1.35, 1.75), (2.39, 3.15),
    (3.81, 4.74), (5.43, 6.16), (6.88, 7.91),
    (8.64, 9.13), (9.82, 10.32), (11.00, 12.16),
    (12.86, 13.21), (13.85, 14.56),
]

silero = [
    (0.20, 1.90), (2.41, 3.21), (3.85, 4.84),
    (5.41, 8.01), (8.58, 9.23), (9.83, 10.41),
    (11.08, 12.27), (12.87, 13.29), (13.89, 14.60),
]

def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))

print("===== PYANNOTE COVERAGE BY SILERO =====")

for i, interval in enumerate(silero, 1):
    covered = sum(overlap(interval, p) for p in pyannote)
    duration = interval[1] - interval[0]
    print(
        f"Silero {i:02d} {interval[0]:.2f}-{interval[1]:.2f}s "
        f"Pyannote coverage={covered:.2f}s ({covered/duration*100:.1f}%)"
    )

print("\n===== PYANNOTE REGIONS OUTSIDE SILERO =====")

for i, interval in enumerate(pyannote, 1):
    covered = sum(overlap(interval, s) for s in silero)
    duration = interval[1] - interval[0]
    print(
        f"Pyannote {i:02d} {interval[0]:.2f}-{interval[1]:.2f}s "
        f"Silero coverage={covered:.2f}s ({covered/duration*100:.1f}%)"
    )
