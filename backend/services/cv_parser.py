import fitz  # PyMuPDF
import json
from schemas import CandidateProfile

def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Extrait le texte d'un fichier PDF à l'aide de PyMuPDF.
    Si le texte est vide (scan), on devrait en théorie utiliser un modèle de Vision (Qwen3.5-VL),
    mais pour le MVP, on se concentre sur l'extraction directe du texte.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text("text") + "\n"
    return text

def parse_cv_with_llm(cv_text: str) -> CandidateProfile:
    """
    Cette fonction simule l'appel au LLM (ex: Qwen3.5-9B) pour extraire 
    structurer le texte du CV en objet JSON correspondant au schéma Pydantic.
    Pour l'instant, c'est un mock en attendant l'intégration du vrai modèle.
    """
    
    # TODO: Remplacer ce mock par un appel API à vLLM ou HuggingFace Pipeline (Qwen)
    # prompt = f"Extrais les informations suivantes au format JSON strictement basé sur ce CV:\n{cv_text}"
    
    # Mocking the LLM response
    mock_data = {
        "competences": ["Python", "FastAPI", "React", "Machine Learning"],
        "experiences": [
            {
                "title": "Développeur Fullstack",
                "company": "Tech Corp",
                "duration": "2022 - 2024",
                "description": "Développement d'applications web"
            }
        ],
        "diplomes": [
            {
                "degree": "Ingénieur Logiciel",
                "institution": "Université de Technologie",
                "year": "2022"
            }
        ],
        "langues": ["Français", "Anglais", "Arabe"],
        "preuves_source": "Texte extrait brut du CV utilisé comme preuve...",
        "consentements": True
    }
    
    return CandidateProfile(**mock_data)

def process_cv_file(pdf_bytes: bytes) -> CandidateProfile:
    text = extract_text_from_pdf(pdf_bytes)
    
    if not text.strip():
        # Fallback Vision (Hors MVP immédiat, mais prévu)
        raise ValueError("Le CV semble être un scan sans texte. L'OCR/Vision est requise.")
        
    profile = parse_cv_with_llm(text)
    return profile
