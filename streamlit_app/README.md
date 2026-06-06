# BreaKHis 100X - Aplikacja Diagnostyczna (UI)

Aplikacja webowa oparta o framework **Streamlit**, służąca do wizualizacji działania wytrenowanego modelu głębokiego uczenia (ResNet18) stworzonego na potrzeby klasyfikacji binarnej tkanek nowotworu piersi (Łagodny vs Złośliwy) przy powiększeniu mikroskopowym 100X.

Oprócz samej predykcji prawdopodobieństwa, aplikacja w locie generuje **mapy cieplne (Grad-CAM)** dla wgrywanego obrazu. Pozwala to (w myśl Explainable AI) na wskazanie lekarzowi-patologowi, w jakim stopniu konkretne skupiska komórek wpłynęły na ostateczną decyzję algorytmu.

---

## 🚀 Jak uruchomić aplikację?

### Krok 1: Przejście do folderu aplikacji
Otwórz terminal (lub wiersz poleceń) na swoim komputerze i przejdź do folderu `streamlit_app` zlokalizowanego wewnątrz projektu:
```bash
cd /Users/kacperklimas/Studies/S2/UMWDM/streamlit_app
```
*(Zmień powyższą ścieżkę, jeżeli w przyszłości przeniesiesz projekt w inne miejsce na dysku).*

### Krok 2: Aktywacja środowiska wirtualnego
Aby nie powodować konfliktów wersji w Twoim systemie, aplikacja korzysta z odizolowanego wirtualnego środowiska (`.venv`). Aktywuj je wpisując komendę:
```bash
source .venv/bin/activate
```
*(Gdy środowisko aktywuje się poprawnie, przed znakiem zachęty w terminalu powinna pojawić się flaga `(.venv)`).*

> [!NOTE] 
> **Pierwsze uruchomienie na innym urządzeniu:**
> Jeśli sklonujesz to repozytorium na inny komputer (gdzie nie ma zbudowanego folderu `.venv`), przed uruchomieniem aplikacji musisz najpierw utworzyć nowe środowisko i zainstalować zależności:
> ```bash
> python3 -m venv .venv
> source .venv/bin/activate
> pip install -r requirements.txt
> ```

### Krok 3: Uruchomienie serwera aplikacji
Mając uruchomione środowisko `.venv`, po prostu wywołaj w konsoli sam plik aplikacji:
```bash
streamlit run app.py
```

Po zatwierdzeniu komendy, Streamlit postawi w tle serwer webowy, a w Twojej domyślnej przeglądarce internetowej powinna automatycznie otworzyć się nowa karta z adresem: 
👉 **`http://localhost:8501`**

Jeśli przeglądarka nie otworzy się automatycznie, wystarczy ręcznie skopiować ten adres URL i wkleić go w pasku wyszukiwarki.

---

## ⚙️ Wymagane pliki lokalne (Dependencies)
Aby aplikacja mogła załadować wagi sieci, musi mieć fizyczny dostęp do struktury katalogowej całego projektu, mianowicie:
* `../runs/final_100x/final_optuna_model.pt` – wag najlepszego zoptymalizowanego modelu ResNet18.
* `../data/processed_100x/preprocessing_config_100x.json` – zapisanych stałych `rgb_mean` oraz `rgb_std` do prawidłowej normalizacji zdjęć wgrywanych przez użytkownika.
