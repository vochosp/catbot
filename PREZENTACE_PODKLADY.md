# Catbot – podklady pro prezentaci

Soubor je určený pro kolegu / další nástroj, který bude psát prezentaci. Všechny údaje vycházejí z kódu v tomto
repozitáři (`catbot.py`, `cat_brain.py`, `camera_fix.py`, `train_obstacle.py`) a z měření na skutečném robotovi.
Kde je něco **neověřeno** nebo **nedokončeno**, je to řečeno otevřeně – do prezentace to patří také.

Stav k 16. 12. 2026.

---

## 1. Zadání a hlavní myšlenka
- Zadání: auto (robot), které **sleduje objekt a hlídá kolizi**.
- Náš nápad: robot se chová jako **kočka**. Sleduje červený bod laseru na podlaze (číhá, vrtí zadkem, skočí), když bod není,
  žije vlastním životem (sedí, courá se, spí, blázní) a **nikdy nenarazí** do překážky.
- Náhradní „hračka“: protože nebyl po ruce laser, má robot přepínač **laser / baterka** (sleduje světelnou skvrnu od baterky).

## 2. Hardware
| Část | Co |
|---|---|
| Robot | NVIDIA **JetBot** (dvě poháněná kola) |
| Počítač | **Jetson Nano 4 GB** (4 jádra ARM, GPU Tegra X1 / Maxwell, JetPack 4.5, Docker) |
| Kamera | Waveshare **IMX219-160** (160° „rybí oko“), 1 kus, bez dalších čidel (žádný lidar, žádný ultrazvuk) |
| Ovládání | Jupyter Lab na robotovi (port 8888), notebooky s tlačítky a posuvníky |

## 3. Software a technologie
- **Python 3.6** na robotovi, **OpenCV 4.1.1**, NumPy 1.19, ipywidgets (ovládací panel).
- **PyTorch 1.7.0** + **torchvision 0.8** (GPU, CUDA) pro neuronovou síť; je tam i TensorRT 7.1.3 (zatím nepoužito).
- Knihovna `jetbot` pro motory a kameru.
- Repozitář na GitHubu: `vochosp/catbot`.
- **90 automatických testů** (`test_catbot.py`), část používá skutečné snímky z robota uložené ve `fixtures/`. Testy se pouští na robotovi.
- Nahrávání souborů na robota a spouštění testů: `tools/jetbot.py` (přes HTTP rozhraní Jupyteru).

## 4. Architektura (jak to teče)
```
kamera -> (oprava obrazu) -> perceive(): najdi laser/baterku + překážky
                          -> StallDetector: uvízl jsem?
                          -> CatBrain (stavový automat chování) -> motory
```
Soubory:
- `cat_brain.py` – **chování** (čistá logika bez kamery a motorů, dá se testovat).
- `catbot.py` – **oči a tělo**: rozpoznání laseru, překážek, detekce zaseknutí, řízení motorů, bezpečnostní vrstva.
- `camera_fix.py` – oprava obrazu kamery.
- `catbot.ipynb` – ovládací panel na robotovi (živý obraz, posuvníky, přepínač Laser/Baterka, bezpečné vypnutí).
- `photo_collector.ipynb` – sběr fotek pro učení.
- `train_obstacle.py` – trénování neuronové sítě „volno / překážka“.

## 5. Kamera
- Obraz se zmenšuje na **224 × 224 px**, barevně (BGR).
- **Fialový/růžový nádech** (příčina: Jetson má pro tuto kameru špatný profil objektivu) je opravený **přímo v Jetsonu** souborem
  `camera_overrides.isp` od Waveshare (nainstalováno 16. 12. 2026, trvalé). Dříve byl nádech opravován softwarově
  (poloměrové zesílení kanálů z kalibrace na bílém papíru); to je teď **vypnuté** (`camera_fix.colour = False`),
  aby se oprava neaplikovala dvakrát.
- **Rybí oko** (zkreslení): v kódu je oprava (`CameraFix`), ale je **vypnutá**; všechny prahy detekce byly laděny na
  nenarovnaném obrazu. K dispozici je i měřený model objektivu z návodu (kalibrace šachovnicí, RMS 0,229 px) a skript
  `tools/calibrate_fisheye.py` pro vlastní kalibraci.

## 6. Co robot hlídá a jak (vnímání)
### 6.1 Laser (hlavní režim)
- Hledá **malý velmi jasný střed (šedá ≥ 230, asi 3×4 px) s červeným okrajem** (`red_min = 25`).
- Ignoruje horní čtvrtinu obrazu (stěny, lampy) – `horizon_fraction = 0.25`.
- Výstup: vodorovná poloha bodu (−1…1) a „blízkost“ (0…1, výška bodu v obraze, tedy vzdálenost).
### 6.2 Baterka (náhradní režim)
- Bez červeného okraje: největší jasná skvrna (≥ 225) v rozmazaném obraze, plocha 20–6000 px.
  Příliš velká skvrna (sluneční zajíček, odlesk okna) se **nebere jako baterka**.
- Přepíná se tlačítkem **Laser / Flashlight**; módy se nepletou (mění se jen 4 hodnoty: jas, červenost, min. a max. plocha).
### 6.3 Překážky – pravidlová detekce (původní řešení, bez učení)
- Podlaha je jednobarevná, takže **čára v zóně těsně před robotem** (řádky 65–90 % obrazu, sloupce 15–85 %) znamená,
  že tam něco stojí.
  1. Cannyho hranový detektor (silné hrany – tmavá taška, židle).
  2. Detektor slabých dlouhých čar (stěna v barvě podlahy), i šikmých (sklony 0, ±0,35, ±0,7). Stíny se vyruší,
     protože jejich hrana mizí pomalu.
  - **Zcela zablokováno**, když čára pokrývá ≥ 55 % šířky; **částečně**, když ≥ 40 % jedné třetiny.
  - Potvrzení ve 2 po sobě jdoucích snímcích. Doba výpočtu ≈ 27 ms / snímek na Nanu.
### 6.4 Detekce zaseknutí (StallDetector)
- Když jedou kola dopředu (≥ 0,10), ale obraz se nemění → uvízl. Každých 0,6 s sleduje body v obraze (optický tok,
  Lucas–Kanade) a měří, jak se obraz „rozšiřuje“ (jízda dopředu = roste). Volná jízda 0,45–1,6 %, zaseknutí −0,07–0,16 %,
  limit 0,3 %, 2 měření za sebou. Otáčení se nepočítá jako pohyb.

## 7. Chování (stavový automat `cat_brain.py`)
- Honění: ALERT → STALK → WIGGLE → POUNCE → RECOVER, SEARCH, BORED.
- Vlastní život: IDLE, WANDER, SETTLE, NAP, ZOOMIES. Nálady **energie** (ubývá při honění, doplňuje se odpočinkem)
  a **zájem** (roste, když se bod hýbe).
- Kolize: **AVOID** (otočit se na místě na stranu, kde je volněji, dokud není 0,4 s čisto), po 8 s bez cesty **RAMPAGE**
  (divoké točení na místě) nebo NAP; **UNSTUCKING** (couvnout, otočit se, zkusit jet vpřed).
- **Bezpečnostní vrstva (platí vždy):** žádný pohyb vpřed, když je cesta zablokovaná, kamera oslepená, hlásí se zaseknutí
  nebo je bod těsně u kol; hlídací „watchdog“ zastaví motory, když přestanou chodit snímky; při jakékoli chybě se motory zastaví;
  v notebooku je tlačítko EMERGENCY STOP.

## 8. Učení překážek neuronovou sítí (nová část)
### 8.1 Proč
Pravidla z čar fungovala v původní místnosti, ale doma se objevily problémy (stíny, světlo baterky, jiná podlaha). Proto
jsme přidali **síť, která z jedné fotky rozhodne „volno / překážka“** – podle oficiálního příkladu JetBot (collision avoidance).
### 8.2 Sběr dat
- Notebook `photo_collector.ipynb`: **Take photo** → **Free space** / **Obstacle** (uloží PNG 224×224 do `dataset/free` a
  `dataset/blocked`). Fotky jsou „surové“, tak jak je vidí robot.
- **242 fotek: 114 volno, 128 překážka.** Různé podlahy (dřevo, koberec, dlaždice), stíny, světelná skvrna od baterky
  (označená jako **volno**), překážky (boty, zásuvka, míč, dveře, stěny, židle, taška).
- Označování: práh/lišta přes cestu je v datech označena nejednotně (část jako volno, část jako překážka). Pro jednu místnost
  to nevadí, jde jen o vyhnutí překážce; je to ale omezení pro jiné prostředí.
### 8.3 Síť a příprava
- **ResNet18** předtrénovaná na ImageNetu (transfer learning), poslední vrstva nahrazena 2 výstupy (volno / překážka).
- Vstup: **šedotónový** obraz 224×224 (barva podlahy se mezi místy liší) opakovaný do 3 kanálů + ImageNet normalizace.
- **Augmentace** při učení: náhodné převrácení zleva doprava, jas, kontrast, šum.
- Učení: Adam, learning rate 1e-4, dávka 32, **12 epoch**, asi **3,5 minuty** na Jetsonu (GPU).
### 8.4 Jak se hodnotilo (poctivě)
- Fotky za sebou jsou skoro stejné, proto se dělí **po scénách** (8 po sobě jdoucích fotek = jedna scéna) a každá čtvrtá scéna
  se **zadrží pro test**. Síť je nikdy při učení neviděla. Trénovací množina 178, testovací 64 (21 volno, 43 překážka).
### 8.5 Výsledek (testovací scény)
| Metoda | Správně | Přehlédnuté překážky | Planý poplach |
|---|---|---|---|
| **Neuronová síť** | **58 / 64 (91 %)** | 3 | 3 |
| Pravidla – plně zablokováno | 32 / 64 (50 %) | 28 | 4 |
| Pravidla – plně nebo částečně | 35 / 64 (55 %) | 20 | 9 |

- Průběh přesnosti po epochách: 90,6 % → 87,5 % → … → 92,2 % → 90,6 % (kolísá kolem 90 %).
- Jedno rozhodnutí sítě trvá ≈ **35 ms** na Nanu (pravidla ≈ 27 ms).
- **Výhrady (říct otevřeně):** testovací sada je malá (64 fotek) a jde o jedno rozdělení, takže 91 % je orientační.
  Pravidla se hodnotila na jednotlivých snímcích bez potvrzení ve 2 snímcích a byla laděna na jiných (původních) fotkách –
  ve skutečné jízdě (s potvrzením ve 2 snímcích) mohou vycházet lépe, než ukazuje tabulka; to jsme neměřili.

## 9. Co je hotové a co ne
**Hotové a ověřené na robotovi:** sledování laseru, vlastní život, detekce zaseknutí, pravidlová detekce překážek,
přepínač laser/baterka (testy), oprava fialové (hardware), sběr fotek, trénování sítě a její porovnání s pravidly.

**Hotové, ale ne fyzicky vyzkoušené v jízdě:** manévr UNSTUCKING, AVOID/RAMPAGE, přepínač laser/baterka na reálném
světle baterky (prahy jsou odhad ze syntetických obrázků).

**Zatím NEhotové:**
- Neuronová síť **už řídí robota** (přepínač „Line rules / Network“ v notebooku, pravidla zůstávají jako záloha;
  při chybě sítě se robot sám vrátí k pravidlům). Aby ji nepletly stíny, musí hlásit překážku 5 snímků za sebou
  (`net_confirm_frames`, jezdec v notebooku). Zaseknutí se hlásí až po ~4,2 s (`stall_confirm_checks` = 7 kontrol po
  0,6 s, jezdec). Obojí je třeba doladit na reálné jízdě. Zbývá doučit na více fotkách.
- Laser nebyl k dispozici – chování s pravým laserem je ověřené z dřívějška, ne v této fázi práce.
- Citlivost laseru (`red_min`) se musí znovu ověřit po přechodu na hardwarovou opravu barev.
- Fotky z místnosti, kde se bude prezentovat, jsou jen malá sada (`fixtures/`); více světla a jiná podlaha tam
  mohou výsledek sítě zhoršit.

## 10. Co zdůraznit v prezentaci (návrh)
1. Nápad „robot-kočka“ místo prostého sledování objektu – a že **bezpečnost je vždy nadřazená** (watchdog, STOP).
2. Dva přístupy k překážkám: **jednoduchá pravidla** → **učená síť**, porovnané na stejných nevidaných fotkách.
3. Poctivé vyhodnocení (dělení po scénách) a otevřeně uvedená omezení.
4. Praktické problémy, které jsme řešili: fialový nádech kamery (hardwarová oprava), rybí oko, laser vs. baterka.
5. Demo: laser/baterka za robotem, překážka před ním; záložní plán – přepnout na pravidla.
