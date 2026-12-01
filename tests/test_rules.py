from rxparse.ner import RuleExtractor, extract_metadata, to_medications


def ents(text):
    return [(e.label, e.text) for e in RuleExtractor().extract(text)]


def meds(text):
    return to_medications(text, RuleExtractor().extract(text))


def test_indian_style_line():
    text = "Tab. Paracetamol 500mg 1-0-1 x 5 days"
    assert ents(text) == [
        ("FORM", "Tab."),
        ("DRUG", "Paracetamol"),
        ("STRENGTH", "500mg"),
        ("FREQUENCY", "1-0-1"),
        ("DURATION", "x 5 days"),
    ]
    [m] = meds(text)
    assert m.drug == "Paracetamol"
    assert m.strength == "500 mg"
    assert m.form == "tablet"
    assert m.frequency_normalized == "twice daily"
    assert m.duration == "5 days"
    assert m.route == "oral"


def test_abbreviated_frequency_and_route():
    [m] = meds("Inj. Ceftriaxone 1 g IV BD for 3 days")
    assert (m.drug, m.strength, m.form, m.route) == (
        "Ceftriaxone",
        "1 g",
        "injection",
        "intravenous",
    )
    assert m.frequency == "BD"
    assert m.frequency_normalized == "twice daily"
    assert m.duration == "3 days"


def test_drug_before_strength_without_form():
    [m] = meds("Digoxin 0.125 mg")
    assert m.drug == "Digoxin"
    assert m.strength == "0.125 mg"


def test_continuation_line_attaches_to_previous_drug():
    text = "Digoxin 0.125 mg\ntablets no. 7\nS 1 dd 1 tablet"
    [m] = meds(text)
    assert m.drug == "Digoxin"
    assert m.form == "tablet"
    assert m.frequency_normalized == "once daily"


def test_multiple_medications():
    text = (
        "Rx\n"
        "1. Tab Amoxicillin 500 mg TDS x 5d\n"
        "2. Cap Omeprazole 20mg OD before food\n"
        "3. Syp Ambroxol 5 ml HS"
    )
    result = meds(text)
    assert [m.drug for m in result] == ["Amoxicillin", "Omeprazole", "Ambroxol"]
    assert [m.form for m in result] == ["tablet", "capsule", "syrup"]
    assert [m.frequency_normalized for m in result] == [
        "three times daily",
        "once daily",
        "at bedtime",
    ]
    assert result[0].duration == "5 days"


def test_two_drugs_on_one_line():
    result = meds("Tab Metformin 500mg BD, Tab Glimepiride 1mg OD")
    assert [(m.drug, m.strength, m.frequency) for m in result] == [
        ("Metformin", "500 mg", "BD"),
        ("Glimepiride", "1 mg", "OD"),
    ]


def test_dates_are_not_frequencies():
    assert ("FREQUENCY", "10-06-2020") not in ents("Date: 10-06-2020")
    assert all(label != "FREQUENCY" for label, _ in ents("10-06-20"))


def test_plain_text_has_no_medications():
    assert meds("This is to certify that the patient consulted on Monday.") == []


def test_metadata():
    doctor, date = extract_metadata("Dr. Anita Rao MBBS\nDate: 12/03/2024\nTab X 5mg")
    assert doctor == "Dr. Anita Rao"
    assert date == "12/03/2024"
    assert extract_metadata("date 1 Nov 1994")[1] == "1 Nov 1994"
    assert extract_metadata("nothing here") == (None, None)


def test_single_letter_form_prefixes():
    result = meds("T. Pantop 40mg OD\nC. Omez 20 mg BD")
    assert [(m.drug, m.form) for m in result] == [("Pantop", "tablet"), ("Omez", "capsule")]


def test_single_letters_without_dot_are_not_forms():
    assert ("FORM", "T") not in ents("Vitamin T gel")


def test_dotted_abbreviation_and_per_volume_strength():
    [m] = meds("Syp. Amoxyclav 228.5 mg/5 ml 5 ml t.d.s. x 5 days")
    assert m.strength == "228.5 mg/5 ml"
    assert m.frequency_normalized == "three times daily"


def test_volume_first_strength():
    [m] = meds("Syr. Calpol (5ml/120mg) 4ml BD")
    assert m.strength == "120 mg/5 ml"


def test_dispense_line_is_not_a_drug():
    assert meds("Disp: 100 mL") == []
