from enum import Enum
from typing import List, Dict, Any

class InterviewState(Enum):
    INIT = "INIT"
    ASK_HR = "ASK_HR"
    ASK_TECH = "ASK_TECH"
    FOLLOW_UP = "FOLLOW_UP"
    REPEAT = "REPEAT"
    ESCALATE = "ESCALATE"
    FINISH = "FINISH"

class InterviewSession:
    def __init__(self, session_id: str, job_id: str, candidate_id: str):
        self.session_id = session_id
        self.job_id = job_id
        self.candidate_id = candidate_id
        self.state = InterviewState.INIT
        self.questions_asked = 0
        self.max_questions = 10 # According to PDF: 6 to 10 questions
        self.history: List[Dict[str, Any]] = []
    
    def next_action(self, candidate_response: str) -> InterviewState:
        """
        Détermine la prochaine action en fonction de la réponse du candidat.
        Dans le MVP, cela pourrait être couplé à un classifieur XGBoost comme suggéré dans le cahier des charges,
        ou géré par des règles déterministes / LLM.
        """
        # Enregistrement dans l'historique
        if candidate_response:
            self.history.append({"role": "candidate", "content": candidate_response})

        # Logique simplifiée de la machine à états
        if self.state == InterviewState.INIT:
            self.state = InterviewState.ASK_HR
        elif self.state == InterviewState.ASK_HR:
            if self.questions_asked >= 3:
                self.state = InterviewState.ASK_TECH
            else:
                # Simulation d'une relance si la réponse est courte
                if len(candidate_response.split()) < 5:
                    return InterviewState.FOLLOW_UP
        elif self.state == InterviewState.ASK_TECH:
            if self.questions_asked >= self.max_questions:
                self.state = InterviewState.FINISH
            else:
                if len(candidate_response.split()) < 10:
                    return InterviewState.FOLLOW_UP
        elif self.state == InterviewState.FOLLOW_UP:
            # Revenir à la question précédente (HR ou TECH)
            # Simplification:
            if self.questions_asked >= 3:
                 self.state = InterviewState.ASK_TECH
            else:
                 self.state = InterviewState.ASK_HR
                 
        if self.state in [InterviewState.ASK_HR, InterviewState.ASK_TECH]:
            self.questions_asked += 1
            
        return self.state

    def generate_prompt(self) -> str:
        """Génère le contexte pour le LLM en fonction de l'état actuel."""
        if self.state == InterviewState.ASK_HR:
            return "Pose une question RH basée sur le profil du candidat."
        elif self.state == InterviewState.ASK_TECH:
            return "Pose une question technique basée sur les compétences du poste."
        elif self.state == InterviewState.FOLLOW_UP:
            return "Le candidat a donné une réponse incomplète. Demande-lui d'approfondir."
        elif self.state == InterviewState.FINISH:
            return "Remercie le candidat et conclus l'entretien."
        return "Bonjour, nous allons commencer l'entretien."
