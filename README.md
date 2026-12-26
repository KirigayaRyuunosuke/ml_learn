Oto kompletny zbiór **10 stopniowanych zadań**, który krok po kroku przeprowadzi Cię od pustego pliku do własnego, działającego projektu w C++17 o nazwie **`MiniML`**.

Zasada jest prosta: **każde kolejne zadanie używa kodu z poprzednich zadań**. Nic nie ląduje w koszu – budujesz projekt z klocków LEGO.

---

# Plan architektury projektu (do podziału na pliki)

Aby uniknąć jednego ogromnego pliku, załóż folder `MiniML/` i rozbijaj kod na osobne pliki nagłówkowe (`.hpp`), które będziesz dołączać (`#include`) w kolejnych etapach:

```text
MiniML/
├── matrix.hpp       <- Zadanie 1 i 2 (plus sliceRows z Zad. 3)
├── dataloader.hpp   <- Zadanie 3
├── scaler.hpp       <- Zadanie 4
├── layer.hpp        <- Zadanie 5, 6 (plus L2 z Zad. 8 i Adam z Zad. 10)
├── network.hpp      <- Zadanie 7 i 8
├── serializer.hpp   <- Zadanie 9
└── main.cpp         <- Testy kolejnych zadań -> na końcu finalny program CLI (Zad. 10)
```
*(Kompilacja w trakcie nauki: `g++ -std=c++17 -O2 main.cpp -o miniml`)*

---

# Zestaw Zadań (Krok po Kroku)

## Etap I: Fundamenty Danych i Macierzy

### Zadanie 1: Macierz 1D (`matrix.hpp`)
**Cel:** Stworzenie podstawowego kontenera na dane liczbowe w ciągłym bloku pamięci.
*   **Wymagania:**
    1. Zdefiniuj strukturę/klasę `Matrix` przechowującą `rows`, `cols` (`size_t`) oraz `std::vector<double> data`.
    2. Napisz konstruktor domyślny oraz konstruktor `Matrix(size_t r, size_t c, double val = 0.0)`.
    3. Przeciąż operator dostępu `operator()(size_t r, size_t c)` w wersji zwykłej (zapis/odczyt) i `const` (tylko odczyt), mapujący 2D na indeks 1D. Dodaj sprawdzanie zakresu (rzucaj `std::out_of_range`, jeśli `r >= rows || c >= cols` – uratuje Cię to przed wieloma błędami w późniejszych zadaniach!).
    4. Napisz metodę `print()` wypisującą macierz na ekran w czytelnej formie wierszami.
*   **Kryterium zaliczenia:** Utwórz w `main.cpp` macierz `2x3`, wpisz do niej liczby od `1` do `6`, wyświetl ją i sprawdź, czy próba odczytu `m(2, 0)` rzuca wyjątek.

---

### Zadanie 2: Algebra Liniowa w `Matrix` (`matrix.hpp`)
**Cel:** Dodanie operacji matematycznych potrzebnych warstwom sieci neuronowej.
*   **Wymagania:** Rozbuduj klasę `Matrix` z Zadania 1 o:
    1. `static Matrix multiply(const Matrix& A, const Matrix& B)` – użyj wydajnej kolejności pętli **`i-k-j`** (pamiętaj o sprawdzeniu niezgodności wymiarów `A.cols != B.rows` i rzuceniu wyjątku!).
    2. `Matrix transpose() const` – zwraca macierz transponowaną `[cols x rows]`.
    3. `void addRowVector(const Matrix& rowVec)` – dodaje wektor wierszowy `[1 x cols]` do każdego wiersza bieżącej macierzy (posłuży nam do dodawania biasu `b`).
*   **Kryterium zaliczenia:** Przejście **Testu 1** z sekcji „Zestawy testowe” poniżej (sprawdzenie dokładnych wyników liczbowych przez `assert`).

---

### Zadanie 3: Ładowarka CSV i tasowanie danych (`matrix.hpp` + `dataloader.hpp`)
**Cel:** Wczytywanie prawdziwych plików tekstowych i przygotowanie podziału na zbiory.
*   **Wymagania:**
    1. W `Matrix` dodaj metodę `Matrix sliceRows(const std::vector<size_t>& indices, size_t start, size_t count) const` – tworzy nową macierz ze wskazanych indeksów wierszy.
    2. W `dataloader.hpp` napisz strukturę `Dataset { Matrix X; Matrix Y; }` oraz funkcję `Dataset loadCSV(const std::string& path)`:
       * Pomija pierwszy wiersz (nagłówek kolumn).
       * Wczytuje dane oddzielone przecinkami.
       * Ostatnia kolumna każdego wiersza trafia do `Y` (`[N x 1]`), a wszystkie wcześniejsze kolumny do `X` (`[N x num_features]`).
    3. Napisz funkcję `splitDataset(const Dataset& full, double train_ratio, double val_ratio, std::mt19937& rng)`, która losowo tasuje indeksy wierszy i zwraca trzy paczki danych: `train`, `val`, `test` (używając `sliceRows`).
*   **Kryterium zaliczenia:** Wczytaj plik `szklarnia_mala.csv` (20 wierszy), podziel go w proporcjach `70% / 15% / 15%` i wypisz wymiary `X` oraz `Y` każdego podzbioru (powinno wyjść kolejno `14`, `3` i `3` wiersze).

---

### Zadanie 4: Standaryzacja Danych (`scaler.hpp`)
**Cel:** Wyrównanie skali cech o różnych jednostkach (np. temperatura vs tysiące luksów).
*   **Wymagania:**
    1. Stwórz klasę `StandardScaler` przechowującą `std::vector<double> mean` i `std::vector<double> stddev`.
    2. Napisz `void fit(const Matrix& X)` – liczy średnią i odchylenie standardowe (populacyjne, dzielone przez `X.rows`) dla każdej kolumny osobno. Jeśli `stddev < 1e-8` (stała kolumna), ustaw je na `1.0`, aby uniknąć dzielenia przez zero.
    3. Napisz `Matrix transform(const Matrix& X) const` – zwraca nową macierz z przeskalowanymi wartościami: $(x - \mu) / \sigma$.
*   **Kryterium zaliczenia:** Przejście **Testu 2** (sprawdzenie konkretnych wartości oraz przypadku stałej kolumny, która nie może zwrócić `NaN`). Następnie podłącz `StandardScaler` do `szklarnia_mala.csv` z Zadania 3 (`fit` tylko na `train.X`, `transform` na `train.X`, `val.X` i `test.X`).

---

## Etap II: Silnik Sieci Neuronowej

### Zadanie 5: Warstwa neuronów – Przejście w przód (`layer.hpp`)
**Cel:** Zbudowanie warstwy `DenseLayer` zdolnej wykonać obliczenie $A = f(X \cdot W + b)$.
*   **Wymagania:**
    1. Stwórz klasę `DenseLayer` korzystającą z `Matrix` z Zadania 1–2.
    2. Dodaj typ wyliczeniowy `enum class Activation { LeakyReLU, Sigmoid };`.
    3. Konstruktor `DenseLayer(size_t in_dim, size_t out_dim, Activation act, std::mt19937& rng)` inicjalizuje `W` losowymi wagami z rozkładu normalnego (He dla `LeakyReLU`, Xavier dla `Sigmoid`) oraz `b` zerami (`[1 x out_dim]`).
    4. Napisz metodę `Matrix forward(const Matrix& X)`, która liczy `last_Z = X * W + b`, nakłada funkcję aktywacji, zapisuje w pamięci obiektu `last_X`, `last_Z`, `last_A` i zwraca `last_A`.
*   **Kryterium zaliczenia:** Przejście **Testu 3** (tymczasowe ręczne nadpisanie `W` i `b` ustalonymi liczbami i sprawdzenie wyniku `forward` dla `LeakyReLU` i `Sigmoid`).

---

### Zadanie 6: Uczenie warstwy – Propagacja wsteczna (`layer.hpp`)
**Cel:** Zrozumienie i zakodowanie algorytmu *Backpropagation* w warstwie `DenseLayer`.
*   **Wymagania:**
    1. Napisz metodę `Matrix backward(const Matrix& d_upstream, double lr, bool is_output_bce)`:
       * Wylicza `dZ`: jeśli `is_output_bce == true` (warstwa końcowa z `Sigmoid` + stratą BCE), `dZ = d_upstream`; w przeciwnym razie mnoży `d_upstream` element po elemencie przez pochodną funkcji aktywacji w punkcie `last_Z`.
       * Liczy gradient wag `dW = last_X^T * dZ` oraz biasów `db` (suma `dZ` po wierszach).
       * Liczy gradient do przekazania niżej: `dA_prev = dZ * W^T`.
       * Aktualizuje `W` oraz `b` w przeciwną stronę do gradientu (z krokiem `lr`).
       * Zwraca `dA_prev`.
*   **Kryterium zaliczenia:** Przejście **Testu 4** (sprawdzenie ręcznie wyliczonej zmiany wag po 1 kroku oraz faktu, że po ponownym `forward` przewidywanie zbliżyło się do celu `Y`).

---

### Zadanie 7: Pełna sieć i pierwszy sukces – Bramka XOR (`network.hpp`)
**Cel:** Połączenie wielu warstw `DenseLayer` w jeden model i rozwiązanie nieliniowego problemu.
*   **Wymagania:**
    1. Stwórz klasę `NeuralNetwork` trzymającą `std::vector<DenseLayer> layers`.
    2. Dodaj metody:
       * `addLayer(size_t in_dim, size_t out_dim, Activation act, std::mt19937& rng)`
       * `Matrix predict(const Matrix& X)` – przepuszcza `X` kolejno przez `forward()` wszystkich warstw.
       * `double trainStep(const Matrix& X_batch, const Matrix& Y_batch, double lr)` – robi `predict`, liczy stratę **Binary Cross-Entropy (BCE)**, liczy początkowe `dZ = (preds - Y_batch) / batch_size`, a następnie cofa gradient przez wszystkie warstwy od końca do początku.
    3. W `main.cpp` napisz funkcję `evaluateAccuracy(...)` liczącą procent poprawnych odpowiedzi (próg `0.5`).
*   **Kryterium zaliczenia:** Wczytaj plik `xor.csv` za pomocą `loadCSV` z Zadania 3, zbuduj sieć `2 -> 8 -> 1` (`LeakyReLU`, potem `Sigmoid`) i wytrenuj ją przez ~1500 epok. Sieć musi osiągnąć **100% skuteczności** na bramce XOR (dla `0` dawać `< 0.05`, dla `1` dawać `> 0.95`).

---

## Etap III: Profesjonalny Trening, Zapis i Aplikacja Końcowa

### Zadanie 8: Duży zbiór, Mini-Batche, Regularyzacja L2 i Early Stopping (`layer.hpp` + `network.hpp`)
**Cel:** Przejście z małych zabawek na realistyczne, zaszumione dane i ochrona przed przeuczeniem.
*   **Wymagania:**
    1. Dodaj parametr `double l2_reg` do `backward` i `trainStep` (kara za duże wagi).
    2. Skompiluj dostarczony poniżej generator `gen_data.cpp`, aby utworzyć zbiór `szklarnia_duza.csv` (1000 pomiarów o 3 bardzo różnych skalach i rozmytej granicy).
    3. Połącz cały pipeline w `main.cpp`: `loadCSV` $\rightarrow$ `splitDataset` (70/15/15) $\rightarrow$ `StandardScaler` $\rightarrow$ `NeuralNetwork` (`3 -> 24 -> 16 -> 1`).
    4. Zaimplementuj pętlę epok z **tasowaniem indeksów treningowych co epokę**, dzieleniem na **mini-batche** (np. `batch_size = 32`) oraz mechanizmem **Early Stopping**: w każdej epoce licz stratę na zbiorze walidacyjnym (`val`), zapamiętuj najlepsze wagi (`best_layers`) i przerwij trening, jeśli przez `patience = 15` epok wynik na `val` nie poprawi się.
*   **Kryterium zaliczenia:** Po przywróceniu `best_layers`, model powinien osiągać **> 92% skuteczności** na całkowicie niewidzianym wcześniej zbiorze `test`.

---

### Zadanie 9: Nieśmiertelność modelu – Serializacja Binarna (`serializer.hpp`)
**Cel:** Zapis wytrenowanej sieci i skalera na dysk, żeby nie trenować od zera przy każdym uruchomieniu.
*   **Wymagania:**
    1. Napisz funkcję `saveModel(const std::string& path, const NeuralNetwork& net, const StandardScaler& scaler)`, która zapisuje w trybie `std::ios::binary`:
       * Stały nagłówek weryfikacyjny (np. 8 bajtów `"MINIML1\0"`),
       * Rozmiar i wektory `mean` oraz `stddev` z `StandardScaler`,
       * Liczbę warstw oraz dla każdej warstwy: `in_dim`, `out_dim`, typ `Activation` oraz surowe bajty macierzy `W` i `b`.
    2. Napisz funkcję `loadModel(const std::string& path, NeuralNetwork& net, StandardScaler& scaler)`, która sprawdza nagłówek i odtwarza cały model.
*   **Kryterium zaliczenia:** W `main.cpp` wytrenuj model z Zadania 8, zapisz go do `model.bin`, utwórz **zupełnie nowe** puste obiekty `NeuralNetwork net2` i `StandardScaler scaler2`, wczytaj do nich `model.bin` i zweryfikuj, że predykcje `net` i `net2` na zbiorze `test` są identyczne (różnica `< 1e-12`).

---

### Zadanie 10: Finał – Spójny program CLI + Optymalizator Adam (`main.cpp` + `layer.hpp`)
**Cel:** Złączenie wszystkiego w profesjonalną aplikację wiersza poleceń i ulepszenie algorytmu uczenia.
*   **Wymagania:**
    1. Przerób `main.cpp` tak, aby obsługiwał argumenty linii poleceń (`int argc, char* argv[]`) w dwóch trybach:
       * **Tryb treningu:** `./miniml --train szklarnia_duza.csv model.bin` (uczy się, ocenia na zbiorze testowym i zapisuje `model.bin`).
       * **Tryb inferencji:** `./miniml --predict model.bin 22.0 55.0 5000.0` (wczytuje `model.bin`, NIE trenuje, skaluje 3 podane liczby wczytanym skalerem i wypisuje decyzję: np. `Szansa przezycia: 98.4% -> TAK`).
    2. **(Wyzwanie na poziom PRO):** Dodaj do `DenseLayer` obsługę optymalizatora **Adam** (wektory `m_W, v_W` oraz `m_b, v_b`, licznik kroków `t`), zamiast prostego `W -= lr * dW`. Porównaj, po ilu epokach zbiega `szklarnia_duza.csv` przy użyciu Adama (`lr = 0.005`) względem zwykłego spadku gradientu.
*   **Kryterium zaliczenia:** Masz kompletne narzędzie wiersza poleceń napisane od zera w czystym C++, które potrafi przyjąć dowolny tabelaryczny plik CSV o klasyfikacji binarnej, nauczyć się go, zapisać swoją wiedzę i odpowiadać na nowe pytania w ułamku milisekundy!

---

# Zestawy Danych i Testy Weryfikacyjne

### Test 1 (do Zadania 2 – `Matrix`)
*   Macierz $A$ (`2x3`): `[[1, 2, 3], [4, 5, 6]]`
*   Macierz $B$ (`3x2`): `[[7, 8], [9, 10], [11, 12]]`
*   Wektor bias (`1x2`): `[1, -4]`
*   **Oczekiwany wynik `multiply(A, B)`:** `[[58, 64], [139, 154]]`
*   **Oczekiwany wynik po `addRowVector(bias)`:** `[[59, 60], [140, 150]]`
*   **Oczekiwany wynik `A.transpose()` (`3x2`):** `[[1, 4], [2, 5], [3, 6]]`

### Test 2 (do Zadania 4 – `StandardScaler`)
*   $X_{train}$ (`3x3`): `[[100, 1, 5], [200, 2, 5], [300, 3, 5]]` *(trzecia kolumna ma same piątki!)*
*   **Oczekiwane `mean`:** `[200.0, 2.0, 5.0]`
*   **Oczekiwane `stddev`:** `[81.649658, 0.816497, 1.0]` *(pamiętaj o ochronie przed dzieleniem przez 0!)*
*   **Oczekiwane `transform(X_train)`:**
    ```text
    [ -1.224745, -1.224745, 0.0 ]
    [  0.000000,  0.000000, 0.0 ]
    [  1.224745,  1.224745, 0.0 ]
    ```
*   Dla nowego wiersza $X_{test} = [400, 4, 5]$, `transform(X_test)` musi dać: `[2.449490, 2.449490, 0.0]`.

### Test 3 (do Zadania 5 – `DenseLayer::forward`)
*   Wejście $X$ (`1x2`): `[2.0, -1.0]`
*   Wagi $W$ (`2x2`): `[[0.5, -0.5], [1.0, 2.0]]`
*   Bias $b$ (`1x2`): `[0.5, -1.0]`
*   Surowe $Z$ przed aktywacją powinno wynosić: `[0.5, -4.0]`.
*   **Oczekiwane `A` dla `LeakyReLU` (alpha=0.01):** `[0.5, -0.04]`
*   **Oczekiwane `A` dla `Sigmoid`:** `[0.622459, 0.017986]`

### Test 4 (do Zadania 6 – `DenseLayer::backward`)
*   Warstwa wyjściowa `2 -> 1` z aktywacją `Sigmoid` (`is_output_bce = true`), `lr = 0.1`.
*   Ustaw ręcznie `W = [[0.0], [0.0]]`, `b = [0.0]`.
*   Podaj `X = [2.0, 1.0]`, cel `Y = [1.0]`.
*   Po `forward()`: wyjdzie `A = 0.5`. Gradient wejściowy dla `backward`: `d_upstream = (0.5 - 1.0) / 1.0 = -0.5`.
*   **Oczekiwane nowe wartości po 1 wywołaniu `backward()`:**
    *   `W(0, 0)` = `+0.10`
    *   `W(1, 0)` = `+0.05`
    *   `b(0, 0)` = `+0.05`
*   Jeśli teraz wywołasz `forward(X)` po raz drugi, wynik `A` musi wzrosnąć z `0.5000` do **`0.574443`**.

---

### Zbiór A: `xor.csv` (do Zadania 7)
Zapisz jako plik `xor.csv`:
```csv
x1,x2,y
0,0,0
0,1,1
1,0,1
1,1,0
```

### Zbiór B: `szklarnia_mala.csv` (do Zadania 3 i 4)
Zapisz jako plik `szklarnia_mala.csv` (3 cechy w bardzo różnych skalach: temperatura, wilgotność, światło w luksach):
```csv
temp,wilg,swiatlo,przezyje
21.0,52.0,4500,1
19.5,48.0,5200,1
23.0,60.0,3800,1
18.0,45.0,6100,1
24.5,55.0,4900,1
20.0,50.0,5000,1
22.5,63.0,4100,1
17.5,42.0,5800,1
25.0,58.0,6500,1
21.5,47.0,3200,1
5.0,50.0,5000,0
37.0,50.0,5000,0
21.0,12.0,5000,0
21.0,94.0,5000,0
21.0,50.0,250,0
21.0,50.0,9800,0
8.0,20.0,800,0
34.0,85.0,9200,0
10.0,88.0,1500,0
32.0,18.0,8700,0
```

### Zbiór C: Generator `gen_data.cpp` tworzący `szklarnia_duza.csv` (do Zadania 8, 9 i 10)
Skompiluj i uruchom ten króciutki program raz, aby wygenerować na dysku plik `szklarnia_duza.csv` z 1000 pomiarów i naturalnym szumem granicznym:
```cpp
#include <fstream>
#include <random>

int main() {
    std::ofstream out("szklarnia_duza.csv");
    out << "temp,wilg,swiatlo,przezyje\n";

    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> d_temp(0.0, 40.0);
    std::uniform_real_distribution<double> d_wilg(0.0, 100.0);
    std::uniform_real_distribution<double> d_lux(0.0, 10000.0);
    std::normal_distribution<double> noise(0.0, 0.08); // Realistyczny szum pomiarowy

    for (int i = 0; i < 1000; ++i) {
        double t = d_temp(rng);
        double w = d_wilg(rng);
        double l = d_lux(rng);

        double dist = ((t - 20.0) / 19.0) * ((t - 20.0) / 19.0)
                    + ((w - 50.0) / 47.0) * ((w - 50.0) / 47.0)
                    + ((l - 5000.0) / 4700.0) * ((l - 5000.0) / 4700.0);

        int label = ((dist + noise(rng)) < 1.0) ? 1 : 0;
        out << t << "," << w << "," << l << "," << label << "\n";
    }
    return 0;
}
```

---
---
---
---

# STREFA PODPOWIEDZI (Nie czytaj, dopóki nie spróbujesz sam!)

*(Przewiń poniżej tylko wtedy, gdy utkniesz w konkretnym zadaniu)*

.
.
.
.
.
.
.
.
.
.

<details>
<summary><strong>Podpowiedź do Zadania 2 (Transpozycja i mnożenie i-k-j)</strong></summary>

*   W `multiply(A, B)` utwórz wynikową macierz `C(A.rows, B.cols, 0.0)`. Zewnętrzna pętla to `i` (po `A.rows`), środkowa `k` (po `A.cols`), wewnętrzna `j` (po `B.cols`). Wyciągnij `double a_ik = A(i, k);` przed pętlę `j`, a w środku pisz `C(i, j) += a_ik * B(k, j);`.
*   W `transpose()` wynikowa macierz ma wymiary `(cols, rows)`, a przypisanie to po prostu `T(c, r) = (*this)(r, c);`.
*   W `addRowVector(rowVec)` sprawdź, czy `rowVec.rows == 1 && rowVec.cols == cols`.

</details>

<details>
<summary><strong>Podpowiedź do Zadania 3 (Pułapki parsera CSV)</strong></summary>

*   Użyj `std::ifstream` + `std::getline(file, line)`. Raz na początku wywołaj `std::getline`, by pominąć nagłówek.
*   **Pułapka Windows/Linux (`\r`):** Jeśli plik CSV był zapisany pod Windows, na końcu linii może zostać znak `'\r'`. Przed parsowaniem linii zrób: `if (!line.empty() && line.back() == '\r') line.pop_back();`.
*   Najpierw wczytaj wszystkie wiersze do tymczasowego `std::vector<std::vector<double>>`. Dzięki temu poznasz dokładnie liczbę wierszy `N` oraz kolumn `C`, i dopiero wtedy zaalokujesz `Matrix X(N, C - 1)` oraz `Matrix Y(N, 1)`.
*   Do `sliceRows` użyj `std::copy_n(&data[src_row * cols], cols, &res.data[i * cols]);` z nagłówka `<algorithm>`.
*   Do tasowania stwórz `std::vector<size_t> idx(N);`, wypełnij go liczbami `0..N-1` za pomocą `std::iota` (`<numeric>`), a potem `std::shuffle(idx.begin(), idx.end(), rng)`.

</details>

<details>
<summary><strong>Podpowiedź do Zadania 4 (Odchylenie standardowe w StandardScaler)</strong></summary>

*   W `fit(X)` potrzebujesz dwóch przejść po macierzy `X` (lub jednego z wzorem na wariancję, ale dwa przejścia są znacznie dokładniejsze numerycznie!):
    1. Pętla zliczająca sumę każdej kolumny $\rightarrow$ dzielisz przez `X.rows` $\rightarrow$ masz `mean[c]`.
    2. Druga pętla sumująca `(X(r, c) - mean[c]) * (X(r, c) - mean[c])` $\rightarrow$ dzielisz przez `X.rows` $\rightarrow$ wyciągasz `std::sqrt` $\rightarrow$ masz `stddev[c]`.
*   Nie zapomnij sprawdzić w `transform`, czy `X.cols == mean.size()`, inaczej wyrzuć wyjątek.

</details>

<details>
<summary><strong>Podpowiedź do Zadania 5 (Inicjalizacja wag i Sigmoid)</strong></summary>

*   Odchylenie standardowe dla rozkładu normalnego przy inicjalizacji wag:
    *   Dla `LeakyReLU`: `std::sqrt(2.0 / in_dim)` (inicjalizacja *He*).
    *   Dla `Sigmoid`: `std::sqrt(1.0 / in_dim)` (inicjalizacja *Xavier*).
*   Przy funkcji `Sigmoid` zabezpiecz `z` przed przepełnieniem funkcji `exp`: `z = std::clamp(z, -50.0, 50.0);` (`<algorithm>`). Bez tego bardzo ujemne liczby mogą wywołać `inf` albo `NaN`.

</details>

<details>
<summary><strong>Podpowiedź do Zadania 6 (Kolejność w backward – NAJWAŻNIEJSZA PUŁAPKA!)</strong></summary>

*   **Nigdy nie aktualizuj wag `W` przed obliczeniem `dA_prev`!** Warstwa niżej potrzebuje gradientu obliczonego względem *starych* wag, tych samych, które brały udział w przejściu `forward()`.
*   Kolejność w `backward`:
    1. Policz `dZ` (jeśli warstwa ukryta z `LeakyReLU`, pochodna to `1.0` dla `last_Z > 0`, a `0.01` w przeciwnym razie; jeśli ukryta z `Sigmoid`, pochodna to `last_A * (1.0 - last_A)`).
    2. `dW = Matrix::multiply(last_X.transpose(), dZ);`
    3. `db` to macierz `[1 x out_dim]` będąca sumą wszystkich wierszy macierzy `dZ` dla każdej kolumny osobno.
    4. `dA_prev = Matrix::multiply(dZ, W.transpose());`
    5. Dopiero teraz zrób pętlę aktualizującą `W.data[i] -= lr * dW.data[i];` i tak samo dla `b`.
    6. Zwróć `dA_prev`.

</details>

<details>
<summary><strong>Podpowiedź do Zadania 7 (Dlaczego XOR może nie chcieć się uczyć?)</strong></summary>

*   Plik `xor.csv` ma tylko **4 wiersze**! Nie używaj tu `splitDataset` (bo zostałoby za mało przykładów). Wytrenuj sieć bezpośrednio na wszystkich 4 wierszach jako jeden batch (`batch_size = 4`).
*   Użyj `StandardScaler` na wejściu XOR – zamieni zera i jedynki na `-1.0` oraz `+1.0`, co bardzo przyspiesza zbieżność!
*   Przy liczeniu straty BCE w `trainStep` pamiętaj o zabezpieczeniu argumentu logarytmu: `double p = std::clamp(preds(i, 0), 1e-7, 1.0 - 1e-7);` (inaczej `log(0)` da `-inf`).
*   Dobry punkt startowy dla XOR: sieć `2 -> 8 -> 1`, `lr = 0.1`, `epochs = 1500`. Jeśli wylosowane wagi przy danym ziarnie `rng` utkną w płaskim miejscu, zwiększ `lr` do `0.2` albo użyj `LeakyReLU` w warstwie ukrytej zamiast `Sigmoid`.

</details>

<details>
<summary><strong>Podpowiedź do Zadania 8 (Early Stopping i L2)</strong></summary>

*   **Regularyzacja L2:** W `DenseLayer::backward` zmień tylko jedną linijkę aktualizacji wag:
    `W.data[i] -= lr * (dW.data[i] + l2_reg * W.data[i]);` (biasów `b` zazwyczaj NIE regularyzujemy przez L2!). Dobre wartości `l2_reg` na start to `1e-4` lub `1e-5`.
*   **Early Stopping:** Skoro `DenseLayer` trzyma wszystkie swoje dane w `std::vector<double>`, to `std::vector<DenseLayer> best_layers = net.layers;` automatycznie wykona pełną, głęboką kopię wszystkich wag sieci! Jeśli `val_loss < best_val_loss - 1e-5`, nadpisujesz `best_layers = net.layers` i zerujesz licznik `no_improve = 0`. Po zakończeniu pętli (lub po `break`) koniecznie przywróć `net.layers = best_layers;`.

</details>

<details>
<summary><strong>Podpowiedź do Zadania 9 (Czytanie i zapis binarny `enum` oraz `Matrix`)</strong></summary>

*   Przy zapisywaniu `enum class Activation` do pliku binarnego rzutuj go na typ o znanym rozmiarze, np. `uint8_t act_val = static_cast<uint8_t>(layer.activation);` i zapisuj 1 bajt.
*   W `loadModel` najpierw wczytaj `in_dim` oraz `out_dim`, potem **zainicjalizuj** macierze `layer.W = Matrix(in_dim, out_dim);` i `layer.b = Matrix(1, out_dim);`, zanim wywołasz `in.read(reinterpret_cast<char*>(layer.W.data.data()), ...)` – w przeciwnym razie wektor `data` będzie pusty i zapiszesz w niezaalokowaną pamięć!
*   Uważaj przy sprawdzaniu nagłówka: `char buf[8]; in.read(buf, 8); if (std::memcmp(buf, "MINIML1\0", 8) != 0) ...` (`<cstring>`).

</details>

<details>
<summary><strong>Podpowiedź do Zadania 10 (CLI + Implementacja Adama w DenseLayer)</strong></summary>

*   **CLI:** Zamień podane po `--predict model.bin` argumenty `argv[3], argv[4], ...` na liczby za pomocą `std::stod(argv[i])` i wrzuć je do macierzy `Matrix input(1, num_features);`. Liczbę cech znasz od razu z wczytanego skalera (`scaler.mean.size()`) – możesz nawet walidować, czy użytkownik podał odpowiednią liczbę argumentów!
*   **Optymalizator Adam w `DenseLayer`:**
    Dodaj do `DenseLayer` wektory: `std::vector<double> m_W, v_W, m_b, v_b;` (w konstruktorze wyzerowane do rozmiaru `W.data.size()` i `b.data.size()`) oraz `size_t t = 0;`.
    W `backward()` na początku zwiększ `t++`, oblicz współczynniki korekcji błędu:
    `double bc1 = 1.0 - std::pow(0.9, t);`
    `double bc2 = 1.0 - std::pow(0.999, t);`
    Następnie dla każdej wagi `i`:
    ```cpp
    double g = dW.data[i] + l2_reg * W.data[i];
    m_W[i] = 0.9 * m_W[i] + 0.1 * g;
    v_W[i] = 0.999 * v_W[i] + 0.001 * g * g;
    double m_hat = m_W[i] / bc1;
    double v_hat = v_W[i] / bc2;
    W.data[i] -= lr * m_hat / (std::sqrt(v_hat) + 1e-8);
    ```
    Analogicznie zaktualizuj `b` (z `m_b`, `v_b`, bez `l2_reg`). Uwaga: Adam lubi mniejszy Learning Rate niż zwykłe SGD – zacznij od `lr = 0.005` lub `0.01`!

</details>
