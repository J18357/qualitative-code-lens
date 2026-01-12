# Qualitative Research Code Explorer

A Flask web application that helps qualitative researchers explore their coded data using AI-powered semantic analysis to identify the most representative quotations for each code.

## Features

- **Excel Upload**: Upload spreadsheets with your qualitative data
- **Code Discovery**: Automatically extract and display all unique codes
- **AI-Powered Analysis**: Use sentence transformers and semantic similarity to find representative quotes
- **Interactive UI**: Modern, responsive interface with Bootstrap styling
- **Semantic Centrality**: Finds quotes that best represent each code's meaning using NLP

## Required Excel Format

Your Excel file must contain these columns:
- `document`: Source document name
- `quotation`: The actual quote text
- `codes`: Comma-separated list of codes assigned to the quote
- `comment`: Any additional comments about the quote

## Setup Instructions

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Create Directory Structure

```
your-project/
├── app.py
├── requirements.txt
├── templates/
│   └── index.html
└── uploads/
```

### 3. Save the Files

1. Save the Flask backend code as `app.py`
2. Create a `templates` folder and save the HTML template as `templates/index.html`
3. Create an `uploads` folder for temporary file storage
4. Save the requirements as `requirements.txt`

### 4. Run the Application

```bash
python app.py
```

The application will start on `http://localhost:5000`

## How It Works

### Semantic Analysis Method

The application uses state-of-the-art NLP techniques based on qualitative research principles:

1. **Sentence Transformers**: Uses the `all-MiniLM-L6-v2` model to create semantic embeddings of quotations
2. **Semantic Centrality**: Calculates which quotes are most semantically similar to all other quotes with the same code
3. **Representative Selection**: Identifies the 3 most "central" quotes that best represent the semantic meaning of each code

### Qualitative Research Foundation

This approach is grounded in qualitative research literature:
- **Prototypical Examples**: Finds quotes that best exemplify the conceptual meaning of codes
- **Semantic Similarity**: Uses contextual understanding rather than simple keyword matching
- **Theoretical Sampling**: Selects quotes that provide the richest representation of each code's meaning

## Usage

1. **Upload Data**: Click "Choose Excel File" and select your coded data
2. **Explore Codes**: View all discovered codes with quotation counts
3. **Analyze Codes**: Click any code to see the 3 most representative quotes
4. **Review Results**: Examine the AI-selected quotes in the popup modal

## Technical Details

- **Backend**: Flask (Python web framework)
- **AI/ML**: Sentence Transformers, scikit-learn
- **Frontend**: Bootstrap 5, vanilla JavaScript
- **File Processing**: pandas, openpyxl
- **Semantic Analysis**: Cosine similarity, centrality scoring

## Customization

You can modify the semantic analysis by:
- Changing the sentence transformer model in `load_sentence_model()`
- Adjusting the number of representative quotes in `find_representative_quotes()`
- Modifying the centrality calculation algorithm
- Adding additional preprocessing steps

## Troubleshooting

- Ensure your Excel file has the exact column names: `document`, `quotation`, `codes`, `comment`
- Check that codes are comma-separated in the `codes` column
- Verify file is in .xlsx or .xls format
- Make sure you have sufficient memory for processing large datasets

## License

This project is designed for academic and research use in qualitative data analysis.