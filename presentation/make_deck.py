import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

D = os.path.dirname(os.path.abspath(__file__))
DARK, RED, GREY = RGBColor(0x22, 0x2B, 0x38), RGBColor(0xD1, 0x49, 0x5B), RGBColor(0x55, 0x5F, 0x6D)
prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
blank = prs.slide_layouts[6]


def text(s, x, y, w, h, lines, size=20, color=DARK, bold=False, align=None):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, ln in enumerate(lines if isinstance(lines, list) else [lines]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ln; p.font.size = Pt(size); p.font.color.rgb = color; p.font.bold = bold; p.space_after = Pt(8)
        if align: p.alignment = align
    return tb


def slide(title, notes=None):
    s = prs.slides.add_slide(blank)
    bar = s.shapes.add_shape(1, 0, 0, Inches(0.25), prs.slide_height); bar.fill.solid(); bar.fill.fore_color.rgb = RED; bar.line.fill.background()
    text(s, 0.6, 0.35, 12, 1, title, 34, DARK, True)
    if notes: s.notes_slide.notes_text_frame.text = notes
    return s


def pic(s, name, x, y, w=None, h=None):
    s.shapes.add_picture(os.path.join(D, name), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


s = prs.slides.add_slide(blank)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = DARK; bg.line.fill.background()
text(s, 0.9, 2.3, 11.5, 1.5, "CatBot", 72, RGBColor(255, 255, 255), True)
text(s, 0.9, 3.7, 11.5, 1.5, ["Robot, který se chová jako kočka:", "honí světlo a nenarazí do překážky"], 28, RGBColor(0xDD, 0xDD, 0xDD))
text(s, 0.9, 6.3, 11, 0.6, "NVIDIA JetBot · Jetson Nano · kamera + neuronová síť", 16, RGBColor(0xAA, 0xAA, 0xAA))

s = slide("Co robot dělá", "Zadání: auto, které sleduje objekt a hlídá kolize.")
text(s, 0.6, 1.5, 6.3, 5, ["Sleduje světlo baterky (nebo laseru) na podlaze: číhá, vrtí zadkem, skáče.",
     "Bez světla žije vlastním životem: sedí, bloumá, dřímá, pobíhá.",
     "Nikdy nejede do překážky. Když se zasekne, couvne a otočí se.",
     "Každý snímek z kamery projde: oči → mozek (stavový automat) → motory."], 21)
text(s, 7.3, 1.7, 5.5, 4.5, ["Kamera 224×224", "↓", "Najdi světlo + najdi překážku", "↓", "Mozek kočky (stavy)", "↓", "Bezpečnostní vrstva", "↓", "Motory"], 22, GREY, False, PP_ALIGN.CENTER)

s = slide("Jak robot pozná překážku: dva způsoby", "Pravidla jsou rychlá a vysvětlitelná, ale na různých podlahách a světle selhávají. Síť se učí z fotek.")
text(s, 0.6, 1.6, 5.9, 5, ["1) Pravidla (OpenCV)", "Podlaha je jednolitá, takže čára blízko před robotem = něco na ní stojí. Hledá hrany a slabé dlouhé čáry.",
     "Rychlé (~27 ms), ale zmatou ho stíny, odlesky a zdi v barvě podlahy."], 20)
text(s, 6.9, 1.6, 5.9, 5, ["2) Neuronová síť (ResNet18)", "Naučená na 242 fotkách z kamery robota, které jsme ručně označili „volno“ / „překážka“.",
     "~35 ms na rozhodnutí, běží na GPU Jetsonu. Pravidla zůstávají jako záloha."], 20)

s = slide("Data: 242 fotek, testováno na nevidených scénách", "Fotky vedle sebe v čase jsou skoro stejné, proto se dělí po scénách (8 fotek = 1 scéna); každá čtvrtá scéna je jen pro test. Test tedy opravdu měří neznámé situace.")
text(s, 0.6, 1.6, 12, 5, ["114 fotek volné podlahy, 128 fotek s překážkou (dřevo, koberec, dlaždice, stíny, světelné skvrny).",
     "Učení: 178 fotek. Test: 64 fotek z jiných scén (21 volno, 43 překážka).",
     "Obrázek se převede na šedou (barva podlahy se mění), přidává se otáčení, jas, kontrast a šum.",
     "Učení trvá ~3,5 minuty přímo na Jetsonu."], 22)

s = slide("Kam se síť dívá (Grad-CAM mapa pozornosti)", "Červená oblast je to, co nejvíc rozhoduje o odpovědi 'překážka'. U překážek leží přesně na předmětu. U volné podlahy se síť občas soustředí na stín robota, ale odpověď zůstane 'volno'.")
pic(s, "heatmaps.png", 0.4, 1.3, w=12.5)

s = slide("ROC křivka: síť proti pravidlům", "ROC ukazuje kompromis mezi zachycenými překážkami a falešnými poplachy při všech možných prazích. Čím blíž levému hornímu rohu, tím lépe. AUC 1.0 = dokonalé, 0.5 = náhoda.")
pic(s, "roc.png", 0.6, 1.3, h=5.9)
text(s, 7.6, 2.0, 5.2, 4.5, ["Síť: AUC 0,97", "Pravidla: AUC 0,64", "Síť zachytí 81 % překážek bez jediného falešného poplachu.",
     "Pravidla jsou na těchto fotkách o málo lepší než náhoda."], 21)

s = slide("Chybovost: 58 z 64 správně", "Pravidla jsou posuzována bez zpožďovací logiky na jednotlivých fotkách, v jízdě se opírají o dva snímky za sebou. Test má jen 64 fotek, výsledek je orientační.")
pic(s, "confusion.png", 0.4, 1.4, w=7.4)
pic(s, "errors.png", 7.9, 1.5, w=5.2)
text(s, 0.6, 5.9, 12, 1.2, "Nejhorší je přehlédnutá překážka. Síť přehlédla 3 z 43, pravidla 28 z 43.", 22, RED, True)

s = slide("Učení a jistota sítě", "Přesnost na testu se ustálí kolem 90 %. Rozdělení jistoty ukazuje, že se síť rozhoduje většinou jasně, jen pár fotek leží u prahu.")
pic(s, "training.png", 0.5, 1.5, w=6.2)
pic(s, "scores.png", 6.8, 1.5, w=6.2)

s = slide("Co ukázala skutečná jízda", "Tyto úpravy vznikly z poznámek majitele po jízdě s robotem.")
text(s, 0.6, 1.5, 12, 5.5, ["Síť v jízdě rozpoznává překážky dobře, ale stín ji někdy na chvilku splašil. → Musí hlásit překážku 5 snímků za sebou (~0,4 s).",
     "Kontrola zaseknutí zasahovala zbytečně brzy. → Hlásí se až po ~4 s bez pohybu; jde vypnout.",
     "Baterka: podlaha má jas max. ~172, světlo baterky 230–250 (na okraji slabší). → Práh 210 a nižší horizont; skvrnu najde ve všech polohách.",
     "Po úpravách: 100 automatických testů prochází, jízda za baterkou funguje."], 21)

s = slide("Omezení a další kroky", "Poctivě: test je malý a z jedné místnosti.")
text(s, 0.6, 1.5, 12, 5.5, ["Malý test (64 fotek), podobné osvětlení; v jiné místnosti může být síť horší. Pomohlo by víc fotek při jiném světle.",
     "Laser zatím nebyl laděn (použita baterka).",
     "Robot nevidí dozadu, couvání je naslepo.",
     "Další: objíždění překážek při honění světla, doučení na dalších fotkách."], 21)
prs.save(os.path.join(D, "CatBot_prezentace.pptx")); print("saved")
