import streamlit as st
import requests

st.set_page_config(page_title="AI Models", page_icon="🤖")

IMDB_API  = "http://127.0.0.1:8000/imdb_model_predict/predict"
AGNEWS_API = "http://127.0.0.1:8000/agnews_model_predict/predict"

page = st.sidebar.selectbox("Бет тандоо", ["IMDB AI Model", "AG News Classifier"])


if page == "IMDB AI Model":
    st.title("IMDB AI Model")
    text = st.text_area("Input some text here", height=160)

    if st.button("Answer"):
        if not text.strip():
            st.warning("Текст жаз.")
        else:
            with st.spinner(""):
                try:
                    response = requests.post(IMDB_API, json={"text": text})
                    response.raise_for_status()
                    data = response.json()
                    label = data["class"]
                    st.success(f"{{'class': '{label}'}}")
                except requests.exceptions.ConnectionError:
                    st.error("API га туташа алган жок. main.py иштетилгенби?")
                except Exception as e:
                    st.error(f"Ошибка: {e}")


elif page == "AG News Classifier":
    st.title("🖊 AG News Text Classifier")
    st.write("Введите текст новости (на любом языке), и модель определит её категорию.")

    text = st.text_area("🗻 Введите текст новости здесь:", height=160)

    if st.button("Классифицировать"):
        if not text.strip():
            st.warning("Текст жаз.")
        else:
            with st.spinner(""):
                try:
                    response = requests.post(AGNEWS_API, json={"text": text})
                    response.raise_for_status()
                    data = response.json()
                    category  = data["class"]
                    st.success(f" Класс: **{category}**")

                except requests.exceptions.ConnectionError:
                    st.error("API га туташа алган жок. main.py иштетилгенби?")
                except Exception as e:
                    st.error(f"Ошибка: {e}")
