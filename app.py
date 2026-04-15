# Streamlit is used to create the web app UI
import streamlit as st

# Torch is used because our model is trained in PyTorch
import torch

# Wikipedia is used for entity linking
import wikipedia

# Transformers library provides BERT model and tokenizer
from transformers import AutoTokenizer, BertForTokenClassification


#LOAD TRAINED MODEL (IMPORTANT FIX)

# Path where we saved the trained model
MODEL_PATH = "./bert-ner-trained"

# Load tokenizer and model from trained folder
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = BertForTokenClassification.from_pretrained(MODEL_PATH)

# Set model to evaluation mode
model.eval()

#MERGE SUBWORDS (FIX WordPiece ISSUE)

def merge_subwords(predictions):
    merged = []
    current_word = ""
    current_tag = ""

    for token, tag in predictions:
        if token.startswith("##"):
            # Join subword
            current_word += token[2:]
        else:
            if current_word:
                merged.append((current_word, current_tag))
            current_word = token
            current_tag = tag

    if current_word:
        merged.append((current_word, current_tag))

    return merged

# PREDICT ENTITIES (NO TRAINING HERE)

def predict_entities(sentence):
    # Capitalize sentence for better consistency
    sentence = sentence.title()
    words = sentence.split()

    # Tokenize input
    encoding = tokenizer(
        words,
        is_split_into_words=True,
        return_tensors="pt"
    )

    # Disable gradient calculation (faster & safe)
    with torch.no_grad():
        outputs = model(**encoding)

    predictions = torch.argmax(outputs.logits, dim=2)[0].tolist()
    word_ids = encoding.word_ids()

    raw_output = []
    for token, word_id, pred in zip(encoding.tokens(), word_ids, predictions):
        if word_id is not None:
            label = model.config.id2label[pred]
            raw_output.append((token, label))

    return merge_subwords(raw_output)

# FILTER USEFUL ENTITIES

def filter_entities(entities):
    clean = []
    for word, tag in entities:
        if tag != "O" and len(word) > 1:
            clean.append((word, tag))
    return clean

# SAFE WIKIPEDIA LINKING (NO CRASH)

def get_wikipedia_info(entity):
    try:
        wikipedia.set_lang("en")
        page = wikipedia.page(entity, auto_suggest=False)

        summary = page.summary.split(".")[0] + "."
        url = page.url

        return summary, url

    except:
        return None, None

# STREAMLIT USER INTERFACE (FINAL)
st.title("Context-Aware Named Entity Recognition")
st.subheader("BERT-based NER with Wikipedia Linking")

text = st.text_input("Enter a sentence")

if text:
    entities = predict_entities(text)
    entities = filter_entities(entities)

    if not entities:
        st.write("No named entities found.")
    else:
        st.subheader("Named Entities & Wikipedia Links")

        for word, tag in entities:
            st.markdown(f"**{word}** → `{tag}`")

            summary, url = get_wikipedia_info(word)
            if summary and url:
                st.markdown(f"[Wikipedia Link]({url})")
                st.write(summary)
            else:
                st.write("No Wikipedia page found.")

