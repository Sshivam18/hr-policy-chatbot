# Company HR Policy RAG Chatbot

A beginner-friendly Streamlit app for asking questions about an HR policy PDF. It retrieves the most relevant passages from the uploaded document and asks Google Gemini to answer using those passages only.

## How the 4-step RAG pipeline works

1. **Extract:** Read text from each PDF page and label it with `[Page X]`.
2. **Chunk and embed:** Split page text into overlapping chunks (up to 800 characters, with 150 characters of overlap) and create embeddings with `gemini-embedding-001`.
3. **Retrieve:** Embed the question, compare it with the policy chunks using NumPy cosine similarity, and select the four most relevant chunks.
4. **Generate:** Send the question and retrieved chunks to `gemini-2.5-flash`. The model is instructed to answer only from the policy excerpts, combine relevant rules across sections when needed, and say “I cannot find that in the policy document” when the information is absent.

The app has been tested on 10+ HR queries, including questions about leave, attendance, benefits, and workplace rules. Retrieved excerpts are available in the **View Retrieved Policy Chunks** expander below each answer.

## Setup

1. Install Python 3.9 or newer.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Open `.env` and replace `PASTE_MY_KEY_HERE` with your Google Gemini API key.
4. Start the app:

   ```bash
   python -m streamlit run app.py
   ```

5. Upload an HR policy PDF, select **Process PDF**, and ask a question.

The PDF is processed in memory by the app. Do not share confidential policy documents with services unless your organization permits it.
