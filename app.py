from flask import Flask, render_template, request, jsonify, redirect, url_for
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import os
from werkzeug.utils import secure_filename
import re
from collections import Counter
import threading
import time
import uuid

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables to store data and cache
current_data = None
themes_data = None
code_theme_mapping = None
sentence_model = None
embeddings_cache = {}  # Cache embeddings by quotation text
analysis_progress = {}  # Track analysis progress

def load_sentence_model():
    """Load the sentence transformer model for semantic analysis"""
    global sentence_model
    if sentence_model is None:
        print("Loading sentence transformer model...")
        # Using a smaller, faster model for better performance
        sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Model loaded successfully!")
    return sentence_model

def preload_model():
    """Preload the model in a background thread"""
    threading.Thread(target=load_sentence_model, daemon=True).start()

def preprocess_text(text):
    """Clean and preprocess text for analysis"""
    if pd.isna(text) or text == '':
        return ''
    # Convert to string and clean
    text = str(text).strip()
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    return text

def extract_codes(codes_string):
    """Extract individual codes from comma-separated string"""
    if pd.isna(codes_string) or codes_string == '':
        return []
    # Split by comma and clean each code
    codes = [code.strip() for code in str(codes_string).split(',')]
    return [code for code in codes if code]

def get_cached_embeddings(quotations, model):
    """Get embeddings with caching to avoid recomputing"""
    embeddings = []
    new_quotations = []
    new_indices = []
    
    # Check cache first
    for i, quote in enumerate(quotations):
        if quote in embeddings_cache:
            embeddings.append(embeddings_cache[quote])
        else:
            new_quotations.append(quote)
            new_indices.append(i)
    
    # Compute embeddings for new quotations
    if new_quotations:
        new_embeddings = model.encode(new_quotations, show_progress_bar=False)
        
        # Cache new embeddings
        for quote, embedding in zip(new_quotations, new_embeddings):
            embeddings_cache[quote] = embedding
        
        # Insert new embeddings in correct positions
        for idx, embedding in zip(new_indices, new_embeddings):
            embeddings.insert(idx, embedding)
    
    return np.array(embeddings)

def calculate_semantic_centrality_fast(quotations, model):
    """
    Optimized version of semantic centrality calculation
    """
    if len(quotations) <= 3:
        return list(range(len(quotations)))
    
    # Get embeddings with caching
    embeddings = get_cached_embeddings(quotations, model)
    
    # Calculate pairwise similarities efficiently
    similarity_matrix = cosine_similarity(embeddings)
    
    # Calculate centrality scores (exclude self-similarity)
    centrality_scores = []
    for i in range(len(quotations)):
        # Exclude self-similarity (diagonal)
        other_similarities = np.concatenate([
            similarity_matrix[i][:i], 
            similarity_matrix[i][i+1:]
        ])
        centrality_scores.append(np.mean(other_similarities))
    
    # Return indices of top 3 most central quotations
    top_indices = np.argsort(centrality_scores)[-3:][::-1]
    return top_indices.tolist()

def find_representative_quotes_for_code(code, df, model):
    """
    Find representative quotes for a single code
    """
    # Filter quotations that contain this code
    code_quotes = []
    quote_indices = []
    
    for idx, row in df.iterrows():
        codes = extract_codes(row['codes'])
        if code in codes:
            quote_text = preprocess_text(row['quotation'])
            if quote_text:
                code_quotes.append(quote_text)
                quote_indices.append(idx)
    
    if not code_quotes:
        return []
    
    if len(code_quotes) <= 3:
        # If 3 or fewer quotes, return all
        result = []
        for i, q in enumerate(code_quotes):
            original_idx = quote_indices[i]
            document = df.loc[original_idx, 'document']
            comment = df.loc[original_idx, 'comment']
            
            result.append({
                'quotation': q,
                'document': document if pd.notna(document) else '',
                'comment': comment if pd.notna(comment) else '',
                'code': code
            })
        return result
    
    # Find most representative quotes using semantic centrality
    top_indices = calculate_semantic_centrality_fast(code_quotes, model)
    
    representative_quotes = []
    for i in top_indices:
        original_idx = quote_indices[i]
        document = df.loc[original_idx, 'document']
        comment = df.loc[original_idx, 'comment']
        
        representative_quotes.append({
            'quotation': code_quotes[i],
            'document': document if pd.notna(document) else '',
            'comment': comment if pd.notna(comment) else '',
            'code': code
        })
    
    return representative_quotes

def extract_codes(codes_string):
    """Extract individual codes from comma-separated string"""
    if pd.isna(codes_string) or codes_string == '':
        return []
    # Split by comma and clean each code
    codes = [code.strip() for code in str(codes_string).split(',')]
    return [code for code in codes if code]

def get_cached_embeddings(quotations, model):
    """Get embeddings with caching to avoid recomputing"""
    embeddings = []
    new_quotations = []
    new_indices = []
    
    # Check cache first
    for i, quote in enumerate(quotations):
        if quote in embeddings_cache:
            embeddings.append(embeddings_cache[quote])
        else:
            new_quotations.append(quote)
            new_indices.append(i)
    
    # Compute embeddings for new quotations
    if new_quotations:
        new_embeddings = model.encode(new_quotations, show_progress_bar=False)
        
        # Cache new embeddings
        for quote, embedding in zip(new_quotations, new_embeddings):
            embeddings_cache[quote] = embedding
        
        # Insert new embeddings in correct positions
        for idx, embedding in zip(new_indices, new_embeddings):
            embeddings.insert(idx, embedding)
    
    return np.array(embeddings)

def calculate_semantic_centrality_fast(quotations, model):
    """
    Optimized version of semantic centrality calculation
    """
    if len(quotations) <= 3:
        return list(range(len(quotations)))
    
    # Get embeddings with caching
    embeddings = get_cached_embeddings(quotations, model)
    
    # Calculate pairwise similarities efficiently
    similarity_matrix = cosine_similarity(embeddings)
    
    # Calculate centrality scores (exclude self-similarity)
    centrality_scores = []
    for i in range(len(quotations)):
        # Exclude self-similarity (diagonal)
        other_similarities = np.concatenate([
            similarity_matrix[i][:i], 
            similarity_matrix[i][i+1:]
        ])
        centrality_scores.append(np.mean(other_similarities))
    
    # Return indices of top 3 most central quotations
    top_indices = np.argsort(centrality_scores)[-3:][::-1]
    return top_indices.tolist()

def find_representative_quotes_for_code(code, df, model):
    """
    Find representative quotes for a single code
    """
    # Filter quotations that contain this code
    code_quotes = []
    quote_indices = []
    
    for idx, row in df.iterrows():
        codes = extract_codes(row['codes'])
        if code in codes:
            quote_text = preprocess_text(row['quotation'])
            if quote_text:
                code_quotes.append(quote_text)
                quote_indices.append(idx)
    
    if not code_quotes:
        return []
    
    if len(code_quotes) <= 3:
        # If 3 or fewer quotes, return all
        result = []
        for i, q in enumerate(code_quotes):
            original_idx = quote_indices[i]
            document = df.loc[original_idx, 'document']
            comment = df.loc[original_idx, 'comment']
            
            result.append({
                'quotation': q,
                'document': document if pd.notna(document) else '',
                'comment': comment if pd.notna(comment) else '',
                'code': code
            })
        return result
    
    # Find most representative quotes using semantic centrality
    top_indices = calculate_semantic_centrality_fast(code_quotes, model)
    
    representative_quotes = []
    for i in top_indices:
        original_idx = quote_indices[i]
        document = df.loc[original_idx, 'document']
        comment = df.loc[original_idx, 'comment']
        
        representative_quotes.append({
            'quotation': code_quotes[i],
            'document': document if pd.notna(document) else '',
            'comment': comment if pd.notna(comment) else '',
            'code': code
        })
    
    return representative_quotes

def find_representative_quotes_for_theme_async(theme_name, theme_codes, df, model, progress_id):
    """
    Find representative quotes for a theme by analyzing all its member codes
    Ensures unique quotations by removing duplicates
    """
    try:
        analysis_progress[progress_id] = {'status': 'starting', 'progress': 5}
        
        all_theme_quotes = []
        seen_quotations = set()  # Track seen quotations to avoid duplicates
        
        # Get representative quotes for each code in the theme
        for i, code in enumerate(theme_codes):
            progress = 10 + (i / len(theme_codes)) * 70  # 10-80% for processing codes
            analysis_progress[progress_id] = {'status': f'analyzing code: {code}', 'progress': int(progress)}
            
            code_quotes = find_representative_quotes_for_code(code, df, model)
            
            # Add only unique quotations
            for quote_data in code_quotes:
                quotation_text = quote_data['quotation']
                if quotation_text not in seen_quotations:
                    seen_quotations.add(quotation_text)
                    all_theme_quotes.append(quote_data)
        
        analysis_progress[progress_id] = {'status': 'selecting best quotes', 'progress': 85}
        
        if not all_theme_quotes:
            analysis_progress[progress_id] = {'status': 'complete', 'progress': 100, 'result': {'quotes': [], 'codes': theme_codes}}
            return
        
        if len(all_theme_quotes) <= 3:
            # If 3 or fewer quotes total, return all
            analysis_progress[progress_id] = {'status': 'complete', 'progress': 100, 'result': {'quotes': all_theme_quotes, 'codes': theme_codes}}
            return
        
        # Extract just the quotation texts for semantic analysis
        quote_texts = [q['quotation'] for q in all_theme_quotes]
        
        # Find most representative quotes across all codes in the theme
        top_indices = calculate_semantic_centrality_fast(quote_texts, model)
        
        representative_quotes = [all_theme_quotes[i] for i in top_indices]
        
        analysis_progress[progress_id] = {'status': 'complete', 'progress': 100, 'result': {'quotes': representative_quotes, 'codes': theme_codes}}
        
    except Exception as e:
        analysis_progress[progress_id] = {'status': 'error', 'progress': 0, 'error': str(e)}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    global current_data, themes_data, code_theme_mapping
    
    # Check that all three files are present
    if 'quotations_file' not in request.files or 'themes_file' not in request.files or 'code_mapping_file' not in request.files:
        return jsonify({'error': 'All three files are required: quotations, themes, and code mapping'}), 400
    
    quotations_file = request.files['quotations_file']
    themes_file = request.files['themes_file']
    code_mapping_file = request.files['code_mapping_file']
    
    if quotations_file.filename == '' or themes_file.filename == '' or code_mapping_file.filename == '':
        return jsonify({'error': 'All three files must be selected'}), 400
    
    try:
        # Save and process quotations file
        quotations_filename = secure_filename(quotations_file.filename)
        quotations_filepath = os.path.join(app.config['UPLOAD_FOLDER'], quotations_filename)
        quotations_file.save(quotations_filepath)
        
        # Save and process themes file
        themes_filename = secure_filename(themes_file.filename)
        themes_filepath = os.path.join(app.config['UPLOAD_FOLDER'], themes_filename)
        themes_file.save(themes_filepath)
        
        # Save and process code mapping file
        code_mapping_filename = secure_filename(code_mapping_file.filename)
        code_mapping_filepath = os.path.join(app.config['UPLOAD_FOLDER'], code_mapping_filename)
        code_mapping_file.save(code_mapping_filepath)
        
        # Read Excel files
        quotations_df = pd.read_excel(quotations_filepath)
        themes_df = pd.read_excel(themes_filepath)
        code_mapping_df = pd.read_excel(code_mapping_filepath)
        
        # Validate quotations file columns
        required_quotations_columns = ['document', 'quotation', 'codes', 'comment']
        missing_quotations_columns = [col for col in required_quotations_columns if col not in quotations_df.columns]
        if missing_quotations_columns:
            return jsonify({'error': f'Quotations file missing required columns: {", ".join(missing_quotations_columns)}'}), 400
        
        # Validate themes file columns
        required_themes_columns = ['theme', 'theme_ID']
        missing_themes_columns = [col for col in required_themes_columns if col not in themes_df.columns]
        if missing_themes_columns:
            return jsonify({'error': f'Themes file missing required columns: {", ".join(missing_themes_columns)}'}), 400
        
        # Validate code mapping file columns
        required_mapping_columns = ['code', 'theme_ID']
        missing_mapping_columns = [col for col in required_mapping_columns if col not in code_mapping_df.columns]
        if missing_mapping_columns:
            return jsonify({'error': f'Code mapping file missing required columns: {", ".join(missing_mapping_columns)}'}), 400
        
        # Store the data
        current_data = quotations_df
        themes_data = themes_df
        code_theme_mapping = code_mapping_df
        
        # Create theme structure for frontend with hierarchical grouping
        themes_with_codes = {}
        
        # Group codes by theme_ID
        for _, row in code_mapping_df.iterrows():
            theme_id = str(row['theme_ID'])  # Convert to string for consistent comparison
            code = row['code']
            
            if theme_id not in themes_with_codes:
                themes_with_codes[theme_id] = []
            themes_with_codes[theme_id].append(code)
        
        # Get all codes in quotations for counting
        all_codes_in_quotations = []
        for codes_string in quotations_df['codes'].dropna():
            codes = extract_codes(codes_string)
            all_codes_in_quotations.extend(codes)
        code_counts = Counter(all_codes_in_quotations)
        
        # Create a dictionary for quick theme lookup by theme_ID
        theme_lookup = {}
        for _, theme_row in themes_df.iterrows():
            theme_id = str(theme_row['theme_ID'])  # Convert to string for consistent comparison
            theme_name = theme_row['theme']
            theme_lookup[theme_id] = theme_name
        
        # Create theme hierarchy
        theme_hierarchy = {}
        
        for theme_id, theme_name in theme_lookup.items():
            if theme_id in themes_with_codes:
                codes_in_theme = themes_with_codes[theme_id]
                theme_quote_count = sum(code_counts.get(code, 0) for code in codes_in_theme)
                
                # Determine if this is a main theme or subtheme
                if any(char.isalpha() for char in theme_id):
                    # This is a subtheme (contains letters like 1A, 1B)
                    parent_id = ''.join(char for char in theme_id if char.isdigit())
                    
                    if parent_id not in theme_hierarchy:
                        theme_hierarchy[parent_id] = {
                            'main_theme': None,
                            'subthemes': []
                        }
                    
                    theme_hierarchy[parent_id]['subthemes'].append({
                        'theme_name': theme_name,
                        'theme_id': theme_id,
                        'codes': codes_in_theme,
                        'quote_count': theme_quote_count
                    })
                else:
                    # This is a main theme (numeric only like 1, 2)
                    if theme_id not in theme_hierarchy:
                        theme_hierarchy[theme_id] = {
                            'main_theme': None,
                            'subthemes': []
                        }
                    
                    theme_hierarchy[theme_id]['main_theme'] = {
                        'theme_name': theme_name,
                        'theme_id': theme_id,
                        'codes': codes_in_theme,
                        'quote_count': theme_quote_count
                    }
        
        # Convert hierarchy to list format for frontend
        themes_list = []
        for parent_id in sorted(theme_hierarchy.keys(), key=lambda x: int(x) if x.isdigit() else float('inf')):
            theme_group = theme_hierarchy[parent_id]
            
            # Add main theme if it exists
            if theme_group['main_theme']:
                main_theme = theme_group['main_theme'].copy()
                main_theme['is_main_theme'] = True
                main_theme['has_subthemes'] = len(theme_group['subthemes']) > 0
                themes_list.append(main_theme)
            
            # Add subthemes
            for subtheme in sorted(theme_group['subthemes'], key=lambda x: x['theme_id']):
                subtheme['is_main_theme'] = False
                subtheme['parent_id'] = parent_id
                if theme_group['main_theme']:
                    subtheme['parent_name'] = theme_group['main_theme']['theme_name']
                else:
                    # If no main theme exists, try to find it in the theme_lookup
                    subtheme['parent_name'] = theme_lookup.get(parent_id, f"Theme {parent_id}")
                themes_list.append(subtheme)
        
        return jsonify({
            'success': True,
            'themes': themes_list,
            'total_quotes': len(quotations_df)
        })
        
    except Exception as e:
        return jsonify({'error': f'Error processing files: {str(e)}'}), 500

@app.route('/analyze_theme', methods=['POST'])
def analyze_theme():
    global current_data, themes_data, code_theme_mapping
    
    if current_data is None or themes_data is None or code_theme_mapping is None:
        return jsonify({'error': 'No data loaded. Please upload all files first.'}), 400
    
    data = request.get_json()
    theme_name = data.get('theme_name')
    theme_codes = data.get('theme_codes')
    
    if not theme_name or not theme_codes:
        return jsonify({'error': 'Theme name and codes are required'}), 400
    
    # Generate unique ID for this analysis
    progress_id = str(uuid.uuid4())
    
    try:
        # Load the model (this will be cached after first load)
        model = load_sentence_model()
        
        # Start analysis in background thread
        analysis_thread = threading.Thread(
            target=find_representative_quotes_for_theme_async,
            args=(theme_name, theme_codes, current_data, model, progress_id),
            daemon=True
        )
        analysis_thread.start()
        
        return jsonify({
            'success': True,
            'progress_id': progress_id
        })
        
    except Exception as e:
        return jsonify({'error': f'Error starting analysis: {str(e)}'}), 500

@app.route('/analysis_progress/<progress_id>')
def get_analysis_progress(progress_id):
    """Get the progress of an ongoing analysis"""
    if progress_id not in analysis_progress:
        return jsonify({'error': 'Invalid progress ID'}), 404
    
    progress_data = analysis_progress[progress_id]
    
    # Clean up completed analyses after returning result
    if progress_data['status'] in ['complete', 'error']:
        result = analysis_progress.pop(progress_id)
        return jsonify(result)
    
    return jsonify(progress_data)

if __name__ == '__main__':
    # Preload the model to improve first-time performance
    print("Starting application and preloading AI model...")
    preload_model()
    app.run(debug=True)