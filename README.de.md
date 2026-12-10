# Die Zeta-Funktion auf der reellen Achse

[English](README.md) · [简体中文](README.zh-CN.md) · Deutsch

Ich habe ζ(s) und ihre erste Ableitung geplottet, um zu sehen, wie schnell sie sich in der Nähe des Pols bei s = 1 ändern. Die blaue Kurve zeigt die Funktion, die orange Kurve ihre Ableitung.

- Die [Gesamtansicht](examples/zeta-main-s-1.02-to-10.png) deckt 1.02 ≤ s ≤ 10 ab. Beide vertikalen Achsen sind linear. Am linken Endpunkt beträgt die Ableitung etwa −2499.93.
- Die [Detailansicht](examples/zeta-zoom-s-1.1-to-5.png) deckt 1.1 ≤ s ≤ 5 ab. Bei s = 5 beträgt die Ableitung etwa −0.02857. Damit dieser Wert besser ablesbar ist, habe ich für die Ableitung eine Achse verwendet, die für |y| ≤ 0.01 linear und darüber hinaus logarithmisch ist. Der Abstand von −1 bis −0.1 entspricht dem Abstand von −0.1 bis −0.01.

## Das Skript ausführen

Ich habe Python 3.9.6 mit den Paketversionen aus `requirements.txt` verwendet. Sind diese Pakete in der aktiven Python-Umgebung installiert, führe ich diese Befehle im Verzeichnis des Repositorys aus.

```sh
python3 -B generate_zeta_plots.py
python3 -B -m unittest discover -s tests -v
```

Das Skript speichert zwei PNGs mit 3600 × 2400 Pixeln in `outputs/` und ersetzt vorhandene Bilder mit denselben Namen. Mit der Option `--output-dir` wähle ich ein anderes Verzeichnis.

## Wie ich die Kurven zeichne

Ich kombiniere Stützstellen, die gleichmäßig in s verteilt sind, mit Stützstellen, die gleichmäßig in log(s − 1) verteilt sind. ζ(s) und ζ′(s) werte ich mit mpmath bei einer Arbeitsgenauigkeit von 50 Dezimalstellen aus und wandle die Werte dann zum Zeichnen in Gleitkommazahlen um. Die rote gestrichelte Linie markiert den Pol bei s = 1. Die grünen gestrichelten Linien markieren die Grenzwerte 1 für die Funktion und 0 für ihre Ableitung.

Um das Zoom-Intervall zu ändern, bearbeite ich die Grenzen in `make_grid(1.1, 5.0)` in `draw_views`. Zum Beispiel passt `make_grid(1.2, 4.0)` auf dieselben Achsen. Dateiname, Untertitel und Endpunkt-Beschriftungen richten sich nach den Stützstellen. Für andere Bereiche passe ich bei Bedarf auch die Achsengrenzen, Ticks und Positionen der Beschriftungen an. Jedes Panel muss seine Stützstellen, den Pol und seine horizontale Asymptote enthalten.
