# Task 10 · Winkelregularisierung

Die Pflichtgruppen sind abgeschlossen. Es liegen 36 unabhängige Trainingsläufe und 57 Langzeitauswertungen vor.

## Zusammenfassung

Das gemeinsame F-Langzeitprotokoll lieferte bei globalem λ=1 zwei robuste Netze von drei Replikaten, beide mit 256/256 durchgehend exakten Teststarts. Die reife Winkel-RMS auf der Figur betrug 0,000291 und 0,000155 rad/Schritt. Beide Netze zeigten weiterhin langsame Winkeländerungen. Keines der getesteten robusten Modelle erfüllte die strenge Schranke von höchstens 0,1 rad Exkursion aller Zellen im reifen Fenster.

Ein lokal regularisiertes F-Basismodell erhielt seine Form bei ab t=512 vollständig eingefrorenen Winkeln bis t=4096 in 32/32 gepaarten Starts. Die Kontrolltrajektorie blieb in 31/32 exakt. Für diese gereiften Zustände ist dauerhaftes Winkelupdate somit zur Formerhaltung entbehrlich. Die Formation selbst lief weiterhin mit veränderlichen Winkeln.

Bei J wurde λ=0,001 in der globalen und lokalen Variante je in einem von drei Trainingsreplikaten robust (je 256/256 exakte Teststarts). Bei λ=1 war kein J-Netz robust. Dieser Optimierungsbefund entscheidet die prinzipielle Notwendigkeit beweglicher Winkel nicht.

Ein begonnener J-Lauf wurde nach Entdeckung einer falschen festen Zielpixelzahl in der Validierung verworfen und seedgleich neu gestartet. Die Korrektur zählt J mit 21 und F mit 20 Pixeln. Das Archiv `launch_attempts` dokumentiert diesen technischen Fehlversuch sowie einen Setupabbruch vor dem ersten Trainingsupdate.

## Trainingsreplikate

| Netz | Phase | RNG-Seed | Stand | Beste frühe Validierung / Update | t=128 | t=512 | t=1024 | t=4096 | θ-RMS Figur / Rand / fern |
|---|---|---:|---|---|---:|---:|---:|---:|---|
| F global λ=0.001 R1 | Basis | 105720 | getestet | 64/64 bei 4800 | 0/256 | 0/256 | 0/256 | 0/256 | 0.0387 / 0.0456 / 0.2 |
| F global λ=0.001 R1 | Langzeit | 105720 | getestet | 64/64 bei 1800 | 256/256 | 256/256 | 256/256 | 256/256 | 0.0364 / 0.007 / 0.2 |
| F global λ=0.001 R2 | Basis | 105721 | getestet | 64/64 bei 6000 | 0/256 | 0/256 | 0/256 | 0/256 | 0.00539 / 0.00539 / 0.00539 |
| F global λ=0.001 R2 | Langzeit | 105721 | getestet | 64/64 bei 1500 | 256/256 | 256/256 | 256/256 | 256/256 | 0.0296 / 0.00199 / 0.00144 |
| F global λ=0.001 R3 | Basis | 105722 | getestet | 64/64 bei 5600 | 256/256 | 256/256 | 256/256 | 256/256 | 0.2 / 0.0287 / 0.00615 |
| F global λ=0.001 R3 | Langzeit | 105722 | getestet | 64/64 bei 500 | 256/256 | 256/256 | 256/256 | 256/256 | 0.2 / 0.0127 / 0.0138 |
| F global λ=0.01 R1 | Basis | 105720 | getestet | 64/64 bei 3000 | 0/256 | 0/256 | 0/256 | 0/256 | 0.057 / 0.0311 / 0.2 |
| F global λ=0.01 R1 | Langzeit | 105720 | getestet | 64/64 bei 1000 | 256/256 | 256/256 | 256/256 | 256/256 | 0.00569 / 0.00327 / 0.2 |
| F global λ=0.01 R2 | Basis | 105721 | getestet | 64/64 bei 5400 | 0/256 | 0/256 | 0/256 | 0/256 | 0.0151 / 0.0134 / 0.0122 |
| F global λ=0.01 R2 | Langzeit | 105721 | getestet | 64/64 bei 1800 | 256/256 | 256/256 | 220/256 | 0/256 | 0.02 / 0.00735 / 0.00562 |
| F global λ=0.01 R3 | Basis | 105722 | getestet | 64/64 bei 6000 | 256/256 | 0/256 | 0/256 | 0/256 | 0.00277 / 0.00517 / 0.00211 |
| F global λ=0.01 R3 | Langzeit | 105722 | getestet | 64/64 bei 1400 | 256/256 | 256/256 | 256/256 | 256/256 | 0.00285 / 0.00602 / 0.000415 |
| F global λ=0.1 R1 | Basis | 105720 | getestet | 64/64 bei 5000 | 256/256 | 32/256 | 32/256 | 32/256 | 0.00534 / 0.000446 / 0.000371 |
| F global λ=0.1 R1 | Langzeit | 105720 | getestet | 64/64 bei 1400 | 256/256 | 256/256 | 256/256 | 256/256 | 0.00163 / 0.000831 / 6.5e-05 |
| F global λ=0.1 R2 | Basis | 105721 | getestet | 64/64 bei 6000 | 0/256 | 0/256 | 0/256 | 0/256 | 0.00449 / 0.00395 / 0.000158 |
| F global λ=0.1 R2 | Langzeit | 105721 | getestet | 64/64 bei 1800 | 256/256 | 256/256 | 0/256 | 0/256 | 0.00663 / 0.00492 / 2.75e-05 |
| F global λ=0.1 R3 | Basis | 105722 | getestet | 64/64 bei 4800 | 256/256 | 0/256 | 0/256 | 0/256 | 0.00354 / 0.00243 / 0.00261 |
| F global λ=0.1 R3 | Langzeit | 105722 | getestet | 64/64 bei 1700 | 256/256 | 256/256 | 256/256 | 123/256 | 0.00126 / 0.000409 / 1.61e-05 |
| F global λ=0 R1 | Basis | 105720 | getestet | 64/64 bei 6000 | 0/256 | 0/256 | 0/256 | 0/256 | 0.143 / 0.144 / 0.144 |
| F global λ=0 R1 | Langzeit | 105720 | getestet | 64/64 bei 1800 | 238/256 | 4/256 | 2/256 | 0/256 | 0.122 / 0.094 / 0.175 |
| F global λ=0 R2 | Basis | 105721 | getestet | 64/64 bei 5600 | 0/256 | 0/256 | 0/256 | 0/256 | 0.167 / 0.169 / 0.174 |
| F global λ=0 R2 | Langzeit | 105721 | getestet | 64/64 bei 1800 | 256/256 | 256/256 | 256/256 | 256/256 | 0.0183 / 0.00256 / 0.174 |
| F global λ=0 R3 | Basis | 105722 | getestet | 64/64 bei 6000 | 0/256 | 0/256 | 0/256 | 0/256 | 0.191 / 0.0121 / 0.0704 |
| F global λ=0 R3 | Langzeit | 105722 | getestet | 64/64 bei 1400 | 256/256 | 256/256 | 256/256 | 256/256 | 0.194 / 0.00917 / 0.194 |
| F global λ=1 R1 | Basis | 105720 | getestet | 64/64 bei 6000 | 256/256 | 0/256 | 0/256 | 0/256 | 0.00183 / 0.00161 / 1.27e-06 |
| F global λ=1 R1 | Langzeit | 105720 | getestet | 64/64 bei 1300 | 256/256 | 256/256 | 256/256 | 256/256 | 0.000291 / 0.00016 / 1.03e-06 |
| F global λ=1 R2 | Basis | 105721 | getestet | 64/64 bei 5400 | 256/256 | 0/256 | 0/256 | 0/256 | 0.00177 / 0.00177 / 0.000788 |
| F global λ=1 R2 | Langzeit | 105721 | getestet | 64/64 bei 1800 | 256/256 | 256/256 | 256/256 | 256/256 | 0.000155 / 0.000119 / 9.2e-06 |
| F global λ=1 R3 | Basis | 105722 | getestet | 64/64 bei 5600 | 256/256 | 0/256 | 0/256 | 0/256 | 0.00252 / 0.00233 / 0.000427 |
| F global λ=1 R3 | Langzeit | 105722 | getestet | 64/64 bei 800 | 256/256 | 256/256 | 0/256 | 0/256 | 0.0021 / 0.00182 / 6.36e-05 |
| F local λ=0.001 R1 | Basis | 105720 | getestet | 64/64 bei 5800 | 0/256 | 0/256 | 0/256 | 0/256 | 0.141 / 0.142 / 0.2 |
| F local λ=0.001 R1 | Langzeit | 105720 | getestet | 64/64 bei 1300 | 256/256 | 256/256 | 256/256 | 256/256 | 0.00389 / 0.00745 / 0.2 |
| F local λ=0.001 R2 | Basis | 105721 | getestet | 64/64 bei 4200 | 0/256 | 0/256 | 0/256 | 0/256 | 0.11 / 0.111 / 0.115 |
| F local λ=0.001 R2 | Langzeit | 105721 | getestet | 64/64 bei 1100 | 256/256 | 0/256 | 0/256 | 0/256 | 0.116 / 0.117 / 0.124 |
| F local λ=0.001 R3 | Basis | 105722 | getestet | 64/64 bei 6000 | 0/256 | 0/256 | 0/256 | 0/256 | 0.0939 / 0.0137 / 0.0326 |
| F local λ=0.001 R3 | Langzeit | 105722 | getestet | 64/64 bei 1800 | 256/256 | 256/256 | 256/256 | 256/256 | 0.0645 / 0.00638 / 0.0315 |
| F local λ=1 R1 | Basis | 105720 | getestet | 64/64 bei 5600 | 256/256 | 256/256 | 256/256 | 244/256 | 0.000368 / 0.000459 / 0.000253 |
| F local λ=1 R1 | Langzeit | 105720 | getestet | 64/64 bei 1800 | 256/256 | 256/256 | 256/256 | 256/256 | 0.000154 / 0.00011 / 0.000828 |
| F local λ=1 R2 | Basis | 105721 | getestet | 64/64 bei 5600 | 0/256 | 0/256 | 0/256 | 0/256 | 0.00191 / 0.00199 / 0.00234 |
| F local λ=1 R2 | Langzeit | 105721 | getestet | 64/64 bei 1400 | 256/256 | 256/256 | 1/256 | 0/256 | 0.00165 / 0.00171 / 0.00237 |
| F local λ=1 R3 | Basis | 105722 | getestet | 64/64 bei 6000 | 256/256 | 0/256 | 0/256 | 0/256 | 0.000914 / 0.000709 / 0.000376 |
| F local λ=1 R3 | Langzeit | 105722 | getestet | 64/64 bei 1200 | 256/256 | 256/256 | 256/256 | 0/256 | 0.00097 / 0.000675 / 0.000864 |
| J global λ=0.001 R1 | Basis | 105820 | getestet | 64/64 bei 6000 | 182/256 | 29/256 | 27/256 | 27/256 | 0.145 / 0.0148 / 0.00216 |
| J global λ=0.001 R2 | Basis | 105821 | getestet | 64/64 bei 6000 | 0/256 | 0/256 | 0/256 | 0/256 | 0.00876 / 0.00876 / 0.00876 |
| J global λ=0.001 R3 | Basis | 105822 | getestet | 64/64 bei 5400 | 256/256 | 256/256 | 256/256 | 256/256 | 0.00228 / 3.03e-06 / 0.00144 |
| J global λ=0 R1 | Basis | 105820 | getestet | 64/64 bei 6000 | 8/256 | 0/256 | 0/256 | 0/256 | 0.123 / 0.102 / 0.121 |
| J global λ=0 R2 | Basis | 105821 | getestet | 64/64 bei 6000 | 0/256 | 0/256 | 0/256 | 0/256 | 0.161 / 0.161 / 0.161 |
| J global λ=0 R3 | Basis | 105822 | getestet | 64/64 bei 4200 | 255/256 | 227/256 | 227/256 | 227/256 | 0.0828 / 0.0117 / 0.136 |
| J global λ=1 R1 | Basis | 105820 | getestet | 64/64 bei 4400 | 256/256 | 0/256 | 0/256 | 0/256 | 0.00177 / 0.0011 / 0.000715 |
| J global λ=1 R2 | Basis | 105821 | getestet | 64/64 bei 6000 | 0/256 | 0/256 | 0/256 | 0/256 | 0.00665 / 0.00647 / 0.00553 |
| J global λ=1 R3 | Basis | 105822 | getestet | 64/64 bei 6000 | 256/256 | 0/256 | 0/256 | 0/256 | 0.00203 / 0.00197 / 0.000397 |
| J local λ=0.001 R1 | Basis | 105820 | getestet | 64/64 bei 6000 | 0/256 | 0/256 | 0/256 | 0/256 | 0.0182 / 0.0142 / 0.0894 |
| J local λ=0.001 R2 | Basis | 105821 | getestet | 64/64 bei 5600 | 115/256 | 88/256 | 88/256 | 88/256 | 0.0368 / 0.0405 / 0.199 |
| J local λ=0.001 R3 | Basis | 105822 | getestet | 64/64 bei 5600 | 256/256 | 256/256 | 256/256 | 256/256 | 0.00896 / 0.00395 / 0.12 |
| J local λ=1 R1 | Basis | 105820 | getestet | 64/64 bei 5800 | 0/256 | 0/256 | 0/256 | 0/256 | 0.00336 / 0.00334 / 0.00414 |
| J local λ=1 R2 | Basis | 105821 | getestet | 64/64 bei 5800 | 0/256 | 0/256 | 0/256 | 0/256 | 0.0363 / 0.0363 / 0.0367 |
| J local λ=1 R3 | Basis | 105822 | getestet | 64/64 bei 6000 | 256/256 | 0/256 | 0/256 | 0/256 | 0.000708 / 0.001 / 0.000469 |

Die Zahlen pro Zeitpunkt bezeichnen Startzustände mit durchgehend exakter Form seit ihrer ersten exakten Formation. Die Winkelwerte sind RMS der tatsächlichen Inkremente in rad/Schritt im reifen Fenster.

## Gruppenvergleich

| Figur | Strafe | λ | Phase | Robuste Netze / ausgewertete Netze | Mittlere Robustheit je Netz | Median θ-RMS Figur / Rand / fern | Median h-RMS Figur / Rand / fern |
|---|---|---:|---|---:|---:|---|---|
| F | global | 0 | Basis | 0/3 | 0.0% | 0.167 / 0.144 / 0.144 | 0.239 / 0.0561 / 9.43e-07 |
| F | global | 0 | Langzeit | 2/3 | 66.7% | 0.122 / 0.00917 / 0.175 | 0.187 / 0.0384 / 0.00128 |
| F | global | 0.001 | Basis | 1/3 | 33.3% | 0.0387 / 0.0287 / 0.00615 | 0.0117 / 0.0197 / 4.47e-07 |
| F | global | 0.001 | Langzeit | 3/3 | 100.0% | 0.0364 / 0.007 / 0.0138 | 0.0574 / 0.0152 / 5.77e-05 |
| F | global | 0.01 | Basis | 0/3 | 0.0% | 0.0151 / 0.0134 / 0.0122 | 0.0507 / 0.0323 / 0.000152 |
| F | global | 0.01 | Langzeit | 2/3 | 66.7% | 0.00569 / 0.00602 / 0.00562 | 0.0162 / 0.0613 / 1.4e-05 |
| F | global | 0.1 | Basis | 0/3 | 4.2% | 0.00449 / 0.00243 / 0.000371 | 0.287 / 0.0483 / 3.66e-05 |
| F | global | 0.1 | Langzeit | 1/3 | 49.3% | 0.00163 / 0.000831 / 2.75e-05 | 0.112 / 0.0773 / 1.01e-05 |
| F | global | 1 | Basis | 0/3 | 0.0% | 0.00183 / 0.00177 / 0.000427 | 0.7 / 0.478 / 0.00509 |
| F | global | 1 | Langzeit | 2/3 | 66.7% | 0.000291 / 0.00016 / 9.2e-06 | 0.00803 / 0.0172 / 4.34e-06 |
| F | local | 0.001 | Basis | 0/3 | 0.0% | 0.11 / 0.111 / 0.115 | 0.175 / 0.0738 / 1.26e-06 |
| F | local | 0.001 | Langzeit | 2/3 | 66.7% | 0.0645 / 0.00745 / 0.124 | 0.132 / 0.0326 / 4.27e-05 |
| F | local | 1 | Basis | 1/3 | 31.8% | 0.000914 / 0.000709 / 0.000376 | 1.67 / 0.578 / 0.000137 |
| F | local | 1 | Langzeit | 1/3 | 33.3% | 0.00097 / 0.000675 / 0.000864 | 1.44 / 0.48 / 0.000265 |
| J | global | 0 | Basis | 0/3 | 29.6% | 0.123 / 0.102 / 0.136 | 0.285 / 0.169 / 2.43e-06 |
| J | global | 0.001 | Basis | 1/3 | 36.8% | 0.00876 / 0.00876 / 0.00216 | 0.0011 / 0.00045 / 1.93e-06 |
| J | global | 1 | Basis | 0/3 | 0.0% | 0.00203 / 0.00197 / 0.000715 | 0.803 / 0.575 / 0.0452 |
| J | local | 0.001 | Basis | 1/3 | 44.8% | 0.0182 / 0.0142 / 0.12 | 0.038 / 0.0433 / 1.82e-05 |
| J | local | 1 | Basis | 0/3 | 0.0% | 0.00336 / 0.00334 / 0.00414 | 0.902 / 0.489 / 0.00292 |

Ein robustes Netz hält in mindestens 95 % der 256 Teststarts die Form bis t=4096 durchgehend exakt. Die Netzzahl pro Gruppe ist klein. Unterschiede zwischen Initialzuständen desselben Netzes ersetzen keine unabhängigen Trainingsreplikate.

### Gepaarte Änderungen relativ zu λ=0

Die Änderungen werden pro Trainingsseed berechnet und innerhalb einer Gruppe als Median angegeben. Wenn beide Varianten mindestens eines Paars robust sind, gehen nur solche Paare in den Median ein. Bei 0 stabilen Paaren betreffen die Werte alle vorhandenen Paare und können Unterschiede der sichtbaren Form enthalten.

| Figur | Strafe | λ | Phase | Beidseits robuste Paare / Paare | Δ θ-RMS Figur / Rand / fern | Δ h-RMS Figur / Rand / fern | Δ h-Gradient Figur / Rand / fern |
|---|---|---:|---|---:|---|---|---|
| F | global | 0.001 | Basis | 0/3 | -0.105 / -0.0981 / -0.0642 | -0.0461 / -0.0311 / -5.68e-07 | -0.319 / -0.00699 / -1.87e-06 |
| F | global | 0.001 | Langzeit | 2/3 | 0.00862 / 0.0015 / -0.176 | 0.0933 / -0.00878 / -0.000618 | -0.277 / -0.149 / -0.00145 |
| F | global | 0.01 | Basis | 0/3 | -0.152 / -0.113 / -0.0682 | -0.216 / -0.0238 / -2.07e-07 | 1.48 / 0.623 / -3.99e-07 |
| F | global | 0.01 | Langzeit | 1/3 | -0.191 / -0.00315 / -0.194 | -0.17 / 0.0229 / -0.00128 | -0.15 / 0.152 / -0.00297 |
| F | global | 0.1 | Basis | 0/3 | -0.163 / -0.143 / -0.143 | 0.0476 / -0.00776 / 1.9e-05 | 0.548 / 0.132 / 0.00011 |
| F | global | 0.1 | Langzeit | 0/3 | -0.12 / -0.00876 / -0.175 | -0.0746 / 0.0389 / -0.00127 | -0.138 / 0.366 / -0.00293 |
| F | global | 1 | Basis | 0/3 | -0.165 / -0.142 / -0.144 | 0.448 / 0.438 / 0.00508 | 0.281 / 0.171 / 0.0132 |
| F | global | 1 | Langzeit | 1/3 | -0.0181 / -0.00244 / -0.174 | -0.0336 / -0.0145 / -1.58e-05 | -0.146 / 0.076 / -1.59e-05 |
| F | local | 0.001 | Basis | 0/3 | -0.057 / -0.00141 / -0.0378 | -0.0348 / 0.000122 / 3.15e-07 | -0.187 / -0.0201 / -4.63e-07 |
| F | local | 0.001 | Langzeit | 1/3 | -0.13 / -0.00278 / -0.163 | -0.0551 / -0.0058 / -0.00127 | -0.228 / -0.165 / -0.00297 |
| F | local | 1 | Basis | 0/3 | -0.165 / -0.143 / -0.143 | 1.49 / 0.522 / -6.9e-07 | 1.13 / 0.274 / -2.22e-06 |
| F | local | 1 | Langzeit | 0/3 | -0.122 / -0.00849 / -0.174 | 1.26 / 0.441 / -0.00128 | -0.561 / 0.188 / -0.00297 |
| J | global | 0.001 | Basis | 0/3 | -0.0805 / -0.0869 / -0.135 | -0.226 / -0.125 / -3.39e-07 | -0.0312 / 0.0555 / -2.27e-06 |
| J | global | 1 | Basis | 0/3 | -0.121 / -0.101 / -0.136 | 0.492 / 0.0108 / 0.0274 | -0.105 / -0.156 / 0.0377 |
| J | local | 0.001 | Basis | 0/3 | -0.104 / -0.0875 / -0.0164 | -0.239 / -0.126 / 3.32e-06 | 1.19 / 0.0413 / 6.02e-06 |
| J | local | 1 | Basis | 0/3 | -0.119 / -0.0984 / -0.124 | 0.358 / 0.32 / 0.00292 | -0.0692 / 0.24 / 0.0037 |

Für die lokale F-Strafe und die unabhängigen J-Trainings wurden die Dosen 0.001, 1 ausgewählt. Die F-Pilotdaten dienen dabei der Dosisfindung. Die Entscheidung ist in `runs/dose_selection.json` abgelegt.

Für F wurde die gemeinsame Langzeit-Erweiterung ausgelöst. Grundlage waren separate Kalibrierstarts der Kontrollen.

Für J erfüllte mindestens eine unregularisierte Kontrolle das vordefinierte Langzeitkriterium auf den Kalibrierstarts. Daher blieb es für alle Dosen dieser Figur beim 6.000-Update-Protokoll.

Die 90-%-Kalibrierschwelle zur Auslösung der Erweiterung unterscheidet sich von der 95-%-Schwelle für das Etikett robust im 256-Start-Test. Die J-Kontrolle R3 überschritt die erste Schwelle auf den Kalibrierstarts, erreichte im Test aber 227/256 = 88,7 %. Daher wurde J protokollgemäß ohne Erweiterung ausgewertet. Der abschließende F/J-Vergleich umfasst unterschiedliche Trainingshorizonte und wird zusätzlich auf der gemeinsamen Basisphase gezeigt.

## Winkelruhe und h-Dynamik

Das vorab definierte Ruhigkeitskriterium verlangt für jede betrachtete Region RMS(Δθ) ≤ 0,001 rad/Schritt und eine maximale entfaltete Exkursion jeder beobachteten Zelle von höchstens 0,1 rad über t=1024…4096. Es treffen 0 getestete robuste Checkpoints auf dem gesamten Gitter und 0 auf Figur plus Rand zu.

In diesem Trainingsraster wurde kein robustes Modell mit der vorab festgelegten Winkelruhe über das ganze Gitter gefunden. Das Ergebnis zeigt die Grenzen der getesteten Optimierung und Dosen. Eine allgemeine Notwendigkeit wechselnder Winkel folgt daraus nicht.

Robuste Lösungen mit global durchgehend geringer Schritt-RMS (≤0,001 in jeder Region):

- F global λ=1 R1 (Langzeit, 256/256 exakt), regionale θ-RMS 0.000291 / 0.00016 / 0.000117 / 1.03e-06, größte Winkel-Exkursion 5.19 rad.
- F global λ=1 R2 (Langzeit, 256/256 exakt), regionale θ-RMS 0.000155 / 0.000119 / 0.000105 / 9.2e-06, größte Winkel-Exkursion 1.31 rad.
- F local λ=1 R1 (Basis, 244/256 exakt), regionale θ-RMS 0.000368 / 0.000459 / 0.000413 / 0.000253, größte Winkel-Exkursion 4.3 rad.
- F local λ=1 R1 (Langzeit, 256/256 exakt), regionale θ-RMS 0.000154 / 0.00011 / 0.000868 / 0.000828, größte Winkel-Exkursion 5.19 rad.

Eine kleine Schritt-RMS ist mit langsamer Drift über Tausende Schritte vereinbar.

Das robusteste Beispiel im Sinne der kleinsten Figur/Rand-Winkelbewegung für F ist F local λ=1 R1 (Langzeit). Sein h auf der Figur hat RMS-Streuung 0.0117, Schritt-RMS 3.28e-05, Zell-PR 1.23, und einen h-Spektralpeak bei Periode 4.1e+03 Schritten.

Das robusteste Beispiel im Sinne der kleinsten Figur/Rand-Winkelbewegung für J ist J global λ=0.001 R3 (Basis). Sein h auf der Figur hat RMS-Streuung 0.0011, Schritt-RMS 8.35e-06, Zell-PR 1.12, und einen h-Spektralpeak bei Periode 1.02e+03 Schritten.

Die h- und θ-Metriken beruhen auf den ersten 16 gepaarten Teststarts pro Checkpoint. `test.json` vermerkt je Netz, wie viele davon durchgehend exakt blieben. PCA des ganzen 9216D-Gitters verwendet zwei Beispielstarts im 16-Schritt-Raster. Bei instabilen Netzen beschreibt dasselbe Analysefenster die tatsächlich erreichte Dynamik einschließlich Fehlformen.

Eine kompensierende Zunahme der h-Dynamik ist in den stabilen Beispielen nicht durchgehend erkennbar. Im beidseits robusten F-Paar R2 nach Erweiterung sinkt die Figur-Winkel-RMS von 0,0183 bei λ=0 auf 0,000155 bei globalem λ=1. Dabei sinkt die h-RMS von 0,0417 auf 0,00803 und die Schritt-RMS von 0,00451 auf 0,0000204. Die Gitter-Zeit-PCA der beiden Beispiele sinkt von PR≈3,59 auf PR≈1,20. Der h-Gradient am Rand steigt im selben Paar leicht von 1,975 auf 2,051, während er auf der Figur von 2,995 auf 2,849 sinkt. Das ist ein gepaartes Beispiel für gemeinsam gedämpfte θ- und h-Bewegung bei veränderter räumlicher Struktur.

Sehr langsame reife Verläufe haben häufig einen gepoolten h-Spektralpeak im niedrigsten FFT-Bin (Periode 4096 bei einem 3073-Punkte-Fenster). Dieser Wert beschreibt niedrigfrequente Restdrift und weist keine aufgelöste Oszillationsperiode nach. Die separat ausgewiesenen spektral aufgelösten Signale erfordern mindestens vier FFT-Bins, ausreichende Leistung im Peakband und eine detrendete Amplitude von mindestens 10⁻⁵.

## Einfrieren und lokale Pulse

| Netz | Phase | Kontrolle exakt | θ eingefroren | Figur +90° / +180° | Rand +90° / +180° |
|---|---|---:|---:|---|---|
| F global λ=0.001 R3 | Basis | 32/32 | 25/32 | 32/32 / 32/32 | 32/32 / 32/32 |
| F global λ=0 R2 | Langzeit | 32/32 | 32/32 | 0/32 / 0/32 | 32/32 / 0/32 |
| F global λ=1 R2 | Langzeit | 32/32 | 32/32 | 32/32 / 0/32 | 32/32 / 0/32 |
| F local λ=1 R1 | Basis | 32/32 | 32/32 | 21/32 / 0/32 | 32/32 / 0/32 |
| F local λ=1 R1 | Langzeit | 32/32 | 32/32 | 0/32 / 0/32 | 32/32 / 32/32 |
| J global λ=0.001 R3 | Basis | 32/32 | 32/32 | 32/32 / 32/32 | 32/32 / 32/32 |
| J local λ=0.001 R3 | Basis | 32/32 | 30/32 | 32/32 / 0/32 | 32/32 / 32/32 |

Zwei robuste F-Basismodelle wurden zusätzlich ab t=512 bis t=4096 mit gepaarten Kontrollen verfolgt.

| Netz | Kontrolle durchgehend exakt | Freeze durchgehend exakt | Freeze am Ende exakt |
|---|---:|---:|---:|
| F global λ=0.001 R3 | 32/32 | 25/32 | 25/32 |
| F local λ=1 R1 | 31/32 | 32/32 | 32/32 |

Bei F local λ=1 R1 blieben alle exakt geformten Ankerzustände mit festen Winkeln bis t=4096 exakt. Für diese Zustände war nach t=512 kein weiteres Winkelupdate zur Formerhaltung nötig. Während der Morphogenese konnten sich die Winkel ändern.

Die Eingriffe testen das bereits trainierte Netz. Winkelruhe, Abhängigkeit von Restbewegung und Robustheit gegen einzelne Pulse sind getrennte Messergebnisse. Auswahl und h-/θ-/Logit-Antwort zur gepaarten Kontrolle sind bei den jeweiligen Läufen archiviert.

Die optionale harte Trainingsablation mit identisch festen Winkeln gehört nicht zu diesem Versuchsplan.
