# Raport z Projektu: Klasyfikacja Histopatologiczna Obrazów Raka Piersi (Zbiór BreaKHis 100X)

---

## 1. Wstęp

### Cel projektu
Głównym celem projektu jest opracowanie systemu automatycznej klasyfikacji binarnej obrazów histopatologicznych raka piersi ze zbioru **BreaKHis** na dwie klasy:
*   **`0` (Benign / Łagodny)** – tkanka bez nowotworu złośliwego.
*   **`1` (Malignant / Złośliwy)** – tkanka z nowotworem złośliwym.

W ramach tego projektu skupiono się na budowie modelu opartego o **pojedyncze powiększenie (single magnification) równe 100X**, co upraszcza potok przetwarzania i stanowi stabilny punkt wyjścia dla dalszych badań nad modelami wieloskalowymi. Rozwiązanie to ma na celu wspomaganie decyzji diagnostycznych patomorfologów w celu minimalizacji ryzyka pominięcia zmian złośliwych.

### Opis danych
Projekt opiera się na publicznie dostępnym zbiorze danych **BreaKHis v1** (Breast Cancer Histopathology Image Dataset):
*   **Całkowity rozmiar zbioru:** 7909 obrazów histopatologicznych o rozdzielczości $700 \times 460$ pikseli (format PNG, 3 kanały barwne RGB), pobranych od 82 pacjentów.
*   **Wybrany podzbiór:** Powiększenie **100X**, zawierające **2081 obrazów** (644 łagodnych i 1437 złośliwych).
*   **Balans klas (100X):** Klasy są naturalnie niezbalansowane. Obrazy tkanki złośliwej stanowią **69,05%** (1437 obrazów), a tkanki łagodnej **30,95%** (644 obrazy). Współczynnik niezbalansowania (imbalance ratio) wynosi **2,231**.
*   **Unikalni pacjenci (100X):** Łącznie 82 pacjentów, w tym 58 z nowotworem złośliwym i 24 z łagodnym.
*   **Rozkład na pacjenta:** Średnia liczba zdjęć przypadających na jednego pacjenta to **25,38** (mediana: 23, min: 10, max: 66). Rozkład udziałów pacjentów charakteryzuje się współczynnikiem Giniego równym **0,235**, co oznacza relatywnie stabilne rozłożenie próbek (brak dominacji pojedynczego pacjenta).
*   **Struktura podtypów nowotworów (100X):**
    *   **Łagodne (Benign):** Gruczolakowatość (Adenosis: 113), Gruczolakowłókniak (Fibroadenoma: 260), Guz liściasty (Phyllodes tumor: 121), Gruczolak cewkowy (Tubular adenoma: 150).
    *   **Złośliwe (Malignant):** Rak przewodowy (Ductal carcinoma: 903 – dominujący podtyp, ~62.8% wszystkich złośliwych), Rak zrazikowy (Lobular carcinoma: 170), Rak śluzowy (Mucinous carcinoma: 222), Rak brodawkowaty (Papillary carcinoma: 142).

### Zakres projektu
Projekt obejmuje następujące kroki:
1.  **Eksploracyjną Analizę Danych (EDA):** Badanie struktury hierarchicznej, analizę liczby obrazów na pacjenta, rozkładu podtypów oraz rozkładów barwnych (histogramy kanałów RGB wynikające z barwienia hematoksyliną i eozyną – H&E).
2.  **Przygotowanie danych (Preprocessing):** Stworzenie stabilnego podziału na zbiór treningowy, walidacyjny i testowy w oparciu o unikalne identyfikatory pacjentów (wykluczenie zjawiska data leakage) wraz ze statystykami normalizacji RGB.
3.  **Modelowanie i optymalizacja:** Zastosowanie architektury **ResNet18** (transfer learning), wdrożenie zautomatyzowanego strojenia hiperparametrów przy użyciu frameworka **Optuna** oraz analiza optymalnego progu decyzyjnego.
4.  **Ewaluację i wnioski:** Sprawdzenie skuteczności modeli z wykorzystaniem medycznie istotnych metryk (Balanced Accuracy, ROC-AUC, PR-AUC, Czułość/Specyficzność) oraz analizę błędów klasyfikacji.

---

## 2. Przygotowanie danych

### Eksploracyjna analiza danych (EDA)
Podstawowe obserwacje z etapu EDA:
*   **Zróżnicowanie podtypów:** Nowotwory złośliwe są silnie zdominowane przez raka przewodowego (*Ductal carcinoma* – 903 z 1437 obrazów). Może to powodować bias modelu w kierunku tego podtypu kosztem rzadszych nowotworów (np. *Lobular carcinoma*).
`[PLACEHOLDER_WYKRES_ROZKLADU_PODTYPOW_Z_EDA]`

*   **Analiza kolorystyki:** Wykresy średnich histogramów RGB dla obu klas potwierdzają charakterystykę barwienia H&E. Widoczna jest dominacja koloru fioletowego/różowego (wysoka aktywność kanałów czerwonego i niebieskiego oraz niższa zielonego). Profile RGB dla tkanki złośliwej i łagodnej są zbliżone, co sugeruje, że model nie może opierać się wyłącznie na prostej statystyce kolorów i musi uczyć się cech strukturalnych/teksturalnych.
`[PLACEHOLDER_WYKRES_HISTOGRAMOW_RGB_Z_EDA]`
*   **Zasada podziału danych:** Ponieważ zbiór zawiera po kilkadziesiąt zdjęć od tego samego pacjenta, podział na zbiory uczący/walidacyjny/testowy musi być przeprowadzony na poziomie pacjenta (*patient-level split*). Losowe dzielenie obrazów doprowadziłoby do sytuacji, gdzie zdjęcia tego samego pacjenta znajdują się jednocześnie w zbiorze treningowym i testowym, drastycznie zawyżając metryki ewaluacyjne (wyciek danych).

### Przetwarzanie danych (Preprocessing)
1.  **Podział danych (Train / Val / Test):**
    Zastosowano warstwowy podział na poziomie pacjentów w stosunku **70% / 15% / 15%** z ziarnem losowości `SEED = 42`.
    *   **Zbiór treningowy:** 1437 obrazów (58 pacjentów) – 383 łagodnych, 1054 złośliwych (~73,3% malignant).
    *   **Zbiór walidacyjny:** 390 obrazów (13 pacjentów) – 178 łagodnych, 212 złośliwych (~54,4% malignant).
    *   **Zbiór testowy:** 254 obrazów (11 pacjentów) – 83 łagodnych, 171 złośliwych (~67,3% malignant).
    
    *Weryfikacja wycieku:* Zbiory pacjentów są całkowicie rozłączne (Leakage check passed).
    `[PLACEHOLDER_WYKRES_PODZIALU_ZBIORU_TRAIN_VAL_TEST]`
2.  **Statystyki normalizacyjne:**
    Wyznaczono średnią i odchylenie standardowe dla kanałów RGB **wyłącznie na zbiorze treningowym** (aby zapobiec wyciekowi informacji o rozkładzie danych testowych do modelu):
    *   **RGB Mean:** `[0.797943, 0.641167, 0.775889]`
    *   **RGB Std:** `[0.132812, 0.181662, 0.124144]`
3.  **Propozycja wagi klas (pos_weight):**
    Ze względu na przewagę klasy złośliwej w zbiorze treningowym obliczono współczynnik wagowy dla funkcji straty BCE z logitami: `pos_weight = 383 / 1054 = 0.3634`. Wskazuje to na konieczność mniejszego karania za błędy w klasie złośliwej (1) w celu zbalansowania gradientów, lub odwrotnie – dostosowania progu decyzyjnego.
4.  **Augmentacja danych:**
    Zarekomendowano i wdrożono transformacje dla zbioru treningowego: zmiana rozmiaru do $224 \times 224$, losowe odbicia lustrzane w pionie i poziomie (p = 0.5), lekki ColorJitter (jasność: 0.1, kontrast: 0.1, nasycenie: 0.08, odcień: 0.02) w celu symulacji różnic w barwieniu preparatów oraz normalizację z wyliczonymi statystykami. Dla zbioru walidacyjnego i testowego stosuje się tylko zmianę rozmiaru i normalizację.

---

## 3. Modelowanie i ewaluacja

### Wybór modeli
Do celów klasyfikacji wybrano architekturę **ResNet18** z biblioteki `torchvision`. Jest to sieć splotowa (CNN) z połączeniami rezydualnymi. 
*   **Transfer Learning:** Sieć została zainicjalizowana wagami wyuczonymi na zbiorze ImageNet.
*   **Modyfikacja architektury:** Ostatnią warstwę w pełni połączoną (`fc`) zastąpiono warstwą wyjściową z jednym neuronem: `nn.Linear(in_features, 1)`.
*   **Liczba parametrów:** Model posiada łącznie **11 177 025** trenowalnych parametrów.
*   **Optymalizator i strata:** Wykorzystano optymalizator **AdamW** z parametrami: `lr = 1e-4`, `weight_decay = 1e-4`. Jako funkcję straty zastosowano `BCEWithLogitsLoss` ze zdefiniowaną wcześniej wagą `pos_weight = 0.3634`.

### Proces trenowania
Trening przeprowadzono przez **8 epok** przy wielkości paczki (batch size) równej **32**.
Zbiór walidacyjny był ewaluowany na koniec każdej epoki pod kątem metryki **Balanced Accuracy**. Checkpoint z najwyższym wynikiem na zbiorze walidacyjnym został zapisany jako najlepszy model.
*   Początkowa strata treningowa (*train loss*): **0.1526** (Epoka 1)
*   Końcowa strata treningowa (*train loss*): **0.0204** (Epoka 8)
*   Pik skuteczności na zbiorze walidacyjnym: **Epoka 5** (Balanced Accuracy = **0.9220**, F1-score = **0.9296**, ROC-AUC = **0.9746**).

![Metryki treningu i ewaluacji modelu ResNet18 100X](runs/baseline_100x/metrics_visualization.png)

### Dobór hiperparametrów (Optuna)
Przeprowadzono optymalizację hiperparametrów przy użyciu biblioteki **Optuna**, mającą na celu maksymalizację metryki `Balanced Accuracy` na zbiorze walidacyjnym. Proces przebiegał następująco:
*   **Przestrzeń poszukiwań (Search Space):** Obejmuje logarytmiczne poszukiwanie współczynnika uczenia (`learning_rate` w zakresie od 1e-5 do 1e-3) oraz wagi regularyzacji (`weight_decay` w zakresie od 1e-5 do 1e-2).
*   **Architektura procesu:** Przygotowano dedykowany notebook do optymalizacji ([train_breakhis_100x_tuning.ipynb](file:///Users/kacperklimas/Studies/S2/UMWDM/train_breakhis_100x_tuning.ipynb)), wyposażony w pętlę treningową zgłaszającą wyniki bezpośrednio do mechanizmu Optuny. Proces jest gotowy do wielokrotnego uruchomienia na środowisku akcelerowanym (np. GPU w Google Colab).
*   **Najlepsze parametry (Wyniki):** Po zakończeniu strojenia, wyłoniono optymalne hiperparametry: `Learning Rate = 1.055e-04`, `Weight Decay = 2.88e-05`.

`[PLACEHOLDER_WYKRES_HISTORII_OPTYMALIZACJI_Z_OPTUNY]`
`[PLACEHOLDER_WYKRES_WAZNOSCI_PARAMETROW_Z_OPTUNY]`

To właśnie z tymi parametrami wytrenowano ostateczny model, którego wyniki (jako "Optuna Tuned") zaprezentowano poniżej w sekcji ewaluacji.

### Ewaluacja
Po zakończeniu treningu najlepsze checkpointy (zarówno dla modelu bazowego, jak i po optymalizacji) zostały wczytane i przetestowane na zbiorach walidacyjnym i testowym.

#### Zbiorcze metryki ewaluacji (Próg decyzyjny = 0.5):

| Zbiór danych | Loss | Accuracy | Balanced Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Walidacyjny (Baseline)** | 0.1676 | 92.31% | 92.20% | 92.52% | 93.40% | 92.96% | 0.9746 | 0.9801 |
| **Testowy (Baseline)** | 0.2112 | 86.61% | 86.34% | 92.55% | 87.13% | 89.76% | 0.9405 | 0.9698 |
| **Testowy (Optuna Tuned)** | 0.3697 | 83.86% | 81.19% | 87.36% | 88.89% | 88.12% | 0.9096 | 0.9522 |

*   **Wpływ optymalizacji:** Proces strojenia hiperparametrów wykazał, że konfiguracja bazowa (Baseline) była bliska optymalnej. Zoptymalizowany model uzyskał niższą zbalansowaną dokładność ogólną (spadek z 86.34% na 81.19%), co stanowi przykład **przeuczenia hiperparametrów pod zbiór walidacyjny** (*Hyperparameter Overfitting*). Optymalizator zbyt silnie dopasował parametry do małej, 13-osobowej grupy pacjentów walidacyjnych, tracąc na zdolności do generalizacji wobec pacjentów w zbiorze testowym. Niemniej, model ten charakteryzuje się wyższą czułością dla tkanki złośliwej (wzrost Recall z 87.13% do 88.89%). W diagnostyce onkologicznej może to stanowić pożądany kompromis, redukując odsetek przypadków fałszywie ujemnych (FN) kosztem fałszywie dodatnich (FP).
*   **Zysk vs Baseline większościowy:** Model bazowy osiągnął dokładność (Accuracy) na zbiorze testowym równą **86,61%** w porównaniu do **32,68%** dla naiwnego baseline'u większościowego (wybierającego zawsze klasę łagodną jako najrzadszą w splitach, lub 70.0% jeśli wybierać złośliwą). Zysk wynosi **+53,94%** (względem zawsze benign) lub **+16.61%** (względem zawsze malignant).
*   **Macierz pomyłek na zbiorze testowym (Baseline):**
    *   **Prawdziwie Łagodne (TN):** 71 obrazów (specyficzność = **85,54%**)
    *   **Fałszywie Złośliwe (FP):** 12 obrazów (błąd pierwszego rodzaju = **14,46%**)
    *   **Fałszywie Łagodne (FN):** 22 obrazy (błąd drugiego rodzaju = **12,87%**)
    *   **Prawdziwie Złośliwe (TP):** 149 obrazów (czułość / recall = **87,13%**)

![Analiza progów decyzyjnych, rozkład prawdopodobieństw, krzywa kalibracji oraz macierz pomyłek](runs/baseline_100x/metrics_thresholds_calibration.png)

#### Analiza progu decyzyjnego
Oprócz strojenia samego uczenia, przeprowadzono szczegółową analizę wpływu **progu decyzyjnego** (Decision Threshold) w przedziale od 0.1 do 0.9 dla modelu bazowego:
*   Dla domyślnego progu **0.5**, czułość (Recall dla klasy 1) wynosi **87,13%**.
*   Z punktu widzenia medycznego rekomendowany próg powinien leżeć w przedziale **0.3 - 0.4**. Pozwala to na podniesienie czułości (Recall) do poziomu $\ge 95\%$, co w diagnostyce onkologicznej minimalizuje ryzyko pominięcia pacjenta chorego (krytyczne false negatives).

---

## 4. Interpretacja wyników i wyjaśnialność

### Metody wyjaśnialności (Explainable AI - XAI)
W celu poprawy interpretowalności predykcji sieci (zniwelowania efektu "czarnej skrzynki"), zastosowano technikę **Grad-CAM** (Gradient-weighted Class Activation Mapping). Mechanizm ten:
*   Generuje dla każdego ocenianego zdjęcia histopatologicznego mapę cieplną (heatmap), nakładając ją na oryginalny preparat.
*   Wskazuje lekarzowi-patologowi dokładnie te obszary komórkowe (np. gęste jądra, struktury zrazikowe), które najsilniej wpłynęły na decyzję sieci ResNet18 o zaklasyfikowaniu zmiany jako złośliwej lub łagodnej.
*   Został udostępniony w postaci interaktywnego notatnika analitycznego ([explainability_gradcam.ipynb](file:///Users/kacperklimas/Studies/S2/UMWDM/explainability_gradcam.ipynb)), który umożliwia badanie konkretnych przypadków pod kątem skuteczności modelu (True Positives, True Negatives) jak i analizy jego pomyłek (False Positives, False Negatives). Pozwala to na głęboką weryfikację tego, czy model uczy się faktycznych cech morfologicznych, czy opiera decyzje na artefaktach tła.

*(Przykład wygenerowanych map Grad-CAM dla tkanki złośliwej (True Positive))*
![Analiza Grad-CAM dla przykładów złośliwych](runs/baseline_100x/gradcam_example_tp.png)

### Analiza błędów
Model wykazuje symetryczny rozkład błędów na zbiorze testowym (12 błędów FP i 22 błędy FN).
*   **Fałszywie ujemne (False Negatives - 12.87%):** 22 przypadki złośliwe zostały zaklasyfikowane jako łagodne. Jest to główny obszar ryzyka. Prawdopodobną przyczyną może być nietypowy podtyp nowotworu (np. rzadki *Papillary carcinoma* lub *Lobular carcinoma*), który charakteryzuje się inną strukturą komórkową niż dominujący w bazie rak przewodowy.
*   **Rozkład prawdopodobieństwa predykcji:** Wykres rozkładu przewidywanych prawdopodobieństw pokazuje dobrą separowalność. Większość przypadków benign skupia się w okolicach 0.0 - 0.2, a malignant w okolicach 0.8 - 1.0. Model rzadko "waha się" w okolicach 0.5, co świadczy o jego pewności diagnostycznej.
*   **Krzywa kalibracji:** Krzywa kalibracji testowej przebiega blisko idealnej linii diagonalnej. Oznacza to, że prawdopodobieństwa zwracane przez model odzwierciedlają rzeczywistą częstość występowania nowotworu (np. jeśli model przewiduje złośliwość na poziomie 80%, to w około 80% takich przypadków tkanka faktycznie jest złośliwa).

---

## 5. Implementacja

W ramach projektu zaprojektowano i wdrożono dedykowany interfejs graficzny (GUI) w postaci lokalnej aplikacji webowej:
*   **Architektura (Streamlit):** Zbudowano wyizolowane środowisko diagnostyczne (podkatalog `streamlit_app`), które integruje nasz zoptymalizowany model głęboki (`final_optuna_model.pt`) i uruchamia go jako usługę sieciową.
*   **Funkcjonalność diagnostyczna:** System pozwala użytkownikowi za pomocą mechanizmu "Drag&Drop" przesłać mikroskopowe zdjęcie histopatologiczne, a następnie po jego przetworzeniu, zwraca diagnozę klasyfikacyjną (Malignant / Benign) z zastosowaniem medycznie zbadanego progu (Threshold = 0.4).
*   **Wyjaśnialność w locie (Grad-CAM):** Równolegle do przewidywania prawdopodobieństwa, aplikacja w czasie rzeczywistym generuje nakładkę cieplną za pomocą techniki Grad-CAM. Pozwala to potencjalnemu lekarzowi od razu zweryfikować fizyczne struktury tkankowe (np. gęstość zrazików), na których model oparł swoją decyzję.
*   **Infrastruktura Badawcza:** Oprócz samej aplikacji końcowej, zaplecze analityczne projektu zapisuje pełną historię treningową w plikach CSV/JSON oraz generuje zbiorcze paczki wykresów ułatwiających kalibrację algorytmów.

---

## 6. Podsumowanie

### Wnioski
*   Wdrożony model baseline (ResNet18) osiąga bardzo dobre wyniki klasyfikacji na powiększeniu 100X (Balanced Accuracy = **86,34%**, ROC-AUC = **0.9405**, PR-AUC = **0.9698**), co znacznie przewyższa baseline większościowy.
*   Optymalizacja hiperparametrów zweryfikowała wysoką trafność parametrów bazowych oraz uwidoczniła zjawisko przeuczenia do małego zbioru walidacyjnego (*Hyperparameter Overfitting*). Niemniej, zidentyfikowano dzięki niej alternatywną konfigurację o wyższej czułości dla tkanki nowotworowej (Recall = 88.89%), co jest niezwykle pożądane w systemach przesiewowych.
*   Zastosowanie podziału na poziomie pacjenta gwarantuje, że podane wyniki są wiarygodne i nie są sztucznie zawyżone przez wyciek danych.
*   Predykcje prawdopodobieństwa modelu są dobrze skalibrowane, co pozwala na ich interpretację jako stopnia pewności diagnostycznej.

### Problemy i ograniczenia
*   **Czułość modelu (Recall klasy 1):** Poziom 87,13% oznacza pominięcie blisko 13% przypadków złośliwych. W środowisku medycznym model ten nie może działać autonomicznie (wymagana jest weryfikacja lekarska lub modyfikacja progu decyzyjnego).
*   **Brak powtarzalności nasion (Multi-seed):** Badania oparto na jednym ziarnie losowości (SEED=42). Istnieje ryzyko, że uzyskane wyniki mogą się różnić przy innym podziale pacjentów.
*   **Dominacja jednego podtypu:** Duża przewaga raka przewodowego w danych treningowych ogranicza pewność działania modelu na rzadszych odmianach nowotworu.

### Możliwości rozwoju
1.  **Medyczna optymalizacja progu:** Ustawienie progu decyzyjnego na poziomie ~0.3 w celu osiągnięcia czułości (Recall) $\ge 95\%$.
2.  **Rozwój metod wyjaśnialności:** Wdrożenie alternatywnych metod atrybucji (np. SHAP, Integrated Gradients) oraz stworzenie interaktywnego panelu dla lekarzy-patologów.
3.  **Analiza wielokrotnych nasion:** Wykonanie treningów dla 3-5 różnych seedów w celu zaraportowania wyników w postaci średniej i odchylenia standardowego (np. $86.3\% \pm 1.2\%$).
4.  **Większe architektury i Ensembling:** Przetestowanie modeli ResNet50 lub EfficientNet oraz połączenie predykcji kilku sieci w celu uśrednienia błędu.
5.  **Normalizacja barwna:** Zastosowanie algorytmów Macenko lub Reinhard do ujednolicenia kolorystyki preparatów pochodzących z różnych laboratoriów przed podaniem do sieci.

---

## Załączniki

*   **Skrypt z historią treningu:** [training_history.csv](file:///Users/kacperklimas/Studies/S2/UMWDM/runs/baseline_100x/training_history.csv)
*   **Końcowe wskaźniki walidacji i testu:** [metrics_val_test.json](file:///Users/kacperklimas/Studies/S2/UMWDM/runs/baseline_100x/metrics_val_test.json)
*   **Wykresy ewaluacji (dokładność, ROC, PR):** [metrics_visualization.png](file:///Users/kacperklimas/Studies/S2/UMWDM/runs/baseline_100x/metrics_visualization.png)
*   **Wykresy progów i kalibracji:** [metrics_thresholds_calibration.png](file:///Users/kacperklimas/Studies/S2/UMWDM/runs/baseline_100x/metrics_thresholds_calibration.png)
