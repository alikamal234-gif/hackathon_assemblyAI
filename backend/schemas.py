from pydantic import BaseModel, Field
from typing import List, Optional

class Experience(BaseModel):
    title: str
    company: str
    duration: str
    description: Optional[str] = None

class Education(BaseModel):
    degree: str
    institution: str
    year: str

class CandidateProfile(BaseModel):
    id: Optional[str] = None
    competences: List[str] = Field(default_factory=list, description="Liste des compétences techniques et soft skills")
    experiences: List[Experience] = Field(default_factory=list)
    diplomes: List[Education] = Field(default_factory=list)
    langues: List[str] = Field(default_factory=list)
    preuves_source: Optional[str] = Field(None, description="Extrait du texte brut justifiant l'extraction")
    consentements: bool = Field(False, description="Le candidat a consenti au traitement de ses données")

class Job(BaseModel):
    id: str
    titre: str
    langue: str
    seniorite: str
    competences: List[str]
    rubriques: List[str]
    version: str

class Assessment(BaseModel):
    session_id: str
    competence: str
    niveau: int = Field(ge=0, le=4, description="Niveau de 0 à 4")
    citation: str
    incertitude: float
    correction_humaine: Optional[str] = None
