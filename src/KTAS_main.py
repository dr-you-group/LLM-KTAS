"""Adult KTAS workflows for patients aged 15 years and older."""

import pandas as pd
import json, re, ast
from dateutil import parser

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

import os
from pathlib import Path
from dotenv import load_dotenv
import httpx
from openai import OpenAI, AsyncOpenAI
import asyncio


# ========================================== Data preparation ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = Path(current_dir).parent
load_dotenv(project_root / '.env')

# KTAS information
with open(os.path.join(current_dir, '..', 'data', 'KTAS_clean', 'KTAS_adult.json'), 'r', encoding='utf-8') as f:
    json_KTAS_adult = json.load(f)


# LLM prompts
df_prompts = pd.read_csv(os.path.join(current_dir, 'model_prompts.csv'), encoding = 'utf-8-sig')

# Prompt selection function
def get_prompt(aim = str, strategy = str) -> dict:
    system_message = df_prompts.loc[
        (df_prompts['aim'] == aim) & (df_prompts['strategy'] == strategy),
        'system'
    ].iloc[0] # Select the system message

    human_message = df_prompts.loc[
        (df_prompts['aim'] == aim) & (df_prompts['strategy'] == strategy),
        'human'
    ].iloc[0] # Select the human message

    return {"system_message": system_message, "human_message": human_message}

# Vector DB - symptoms
embeddings = HuggingFaceEmbeddings(model_name = os.environ['EMBEDDING_MODEL_PATH'])
faiss_adult_symptoms = FAISS.load_local(str(project_root / os.environ['FAISS_DIR'] / 'adult_symptoms'), embeddings=embeddings, allow_dangerous_deserialization=True)

# LLM
transport = httpx.AsyncHTTPTransport(trust_env = False)
limits = httpx.Limits(
    max_connections=32,
    max_keepalive_connections = 24
)
client = AsyncOpenAI(
    base_url = os.environ['LLM_BASE_URL'],
    api_key = os.environ['LLM_API_KEY'],
    http_client = httpx.AsyncClient(transport = transport, limits = limits)
)

# ================================================================================================

# ===================================== Data preprocessing functions =====================================

# Data splitting function
def split_triage_note(triage_note):

    triage_note_X = dict(list(triage_note.items())[3:-4])
    triage_note_y = dict(list(triage_note.items())[-4:])

    return triage_note_X, triage_note_y

# # None -> "" function
# def fill_na(d):
#     for k, v in d.items():
#         if v == None:
#             d[k] = ""
#         elif isinstance(v, dict):
#             fill_na(v)
#         elif isinstance(v, list):
#             d[k] = ["" if x is None else (fill_na(x) if isinstance(x, dict) else x) for x in v]

#     return d

# Date parsing function
def parse_date(date_str):
    return parser.parse(date_str).date()

# ======================================================================================================

# ========================================== LLM-related functions ==========================================

# Final answer extraction function
def extract_json(response):
    matches = re.findall(r'\{[^{}]*\}', response, flags=re.DOTALL) # All { … } candidates in the string
    json_str = matches[-1] # The last candidate

    # Convert unusual quotation marks
    quotes = {
        "\u201C": '"', "\u201D": '"', "\u201E": '"', "\u201F": '"', "\uFF02": '"',
        "\u2018": "'", "\u2019": "'"
    }
    trans_table = str.maketrans(quotes)
    cleaned = json_str.translate(trans_table)

    return ast.literal_eval(cleaned)

# =================================================================================================

# ========================================== Main symptom identification module ==========================================

# Main symptom classification function
async def symptom_classification(
    *,
    chief_complaint: str,
    additional_notes: str,
    system_message: str = "",
    human_message: str = "",
    llm_token_probs:bool = False,
    timeout: int=None
) -> str | list:
    """Prompt using the chief complaint, additional notes, and KTAS main symptom.
    Select the prompt from 'model_prompts.csv' and pass it in."""

    # Main symptom list
    possible_symptoms = list(json_KTAS_adult['second_order'].keys())

    # prompt
    messages = [
        {"role": "system", "content": system_message.format(possible_symptoms = possible_symptoms)},
        {"role": "user", "content": human_message.format(chief_complaint=chief_complaint, additional_notes=additional_notes)}
    ]

    # model inference
    if llm_token_probs == True: top_logprobs = 5
    else: top_logprobs = None
    try:
        response = await client.chat.completions.create(
            model = os.environ['LLM_MODEL'], # medgemma-27b-text-it, Qwen3.8-27B
            # extra_body={ # remove when not using Qwen3.8-27B
            #     "chat_template_kwargs": {
            #     "enable_thinking": False
            #     }
            # },
            messages = messages,
            temperature = 0,
            logprobs = llm_token_probs,
            top_logprobs = top_logprobs,
            timeout = timeout
        )
        output = response.choices[0].message.content
        if llm_token_probs == True: token_probs = response.choices[0].logprobs.content
        else:token_probs = None

    except Exception as e: # Error
        output = e
        token_probs = e

    try:
        result = extract_json(output)['symptom'] # Extract JSON
    except Exception as e:
        result = e

    return output, token_probs, result


# Main symptom safeguard
def symptom_check(ktas_symptom: str | list):
    db = faiss_adult_symptoms

    if type(ktas_symptom) == str:
        symptom = db.similarity_search(ktas_symptom, k=1)[0].page_content
    elif type(ktas_symptom) == list:
        symptom = [db.similarity_search(s, k=1)[0].page_content for s in ktas_symptom]
    else:
        symptom = ktas_symptom

    return symptom

# ====================================================================================================

# ========================================== Rule-based module ==========================================

# Primary modifier: level of consciousness classification function
def KTAS_LOC(LOC: str) -> dict:

    LOC_U = ['semicomatose', 'comatose'] # TODO: Store possible values in a separate file for easier modification
    LOC_VP = ['drowsy', 'stuporous', 'sedation', 'agitation', 'confused'] # TODO: Store possible values in a separate file for easier modification
    LOC_normal = ['alert'] # TODO: Store possible values in a separate file for easier modification

    modifiers = json_KTAS_adult['first_order']['의식수준']['modifiers']

    if LOC == None:
        result = {'modifier': "확인불가", 'KTAS_level': 777}
    else:
        LOC = LOC.lower()
        if LOC in LOC_U:
            result = modifiers[0] # Level 1
        elif LOC in LOC_VP:
            result = modifiers[1] # Level 2
        elif LOC in LOC_normal:
            result = {'modifier': "햬당없음", 'KTAS_level': 888}
        else: # Error
            result = {'modifier': '매칭 오류. 사전 정의된 값이 아닙니다', 'KTAS_level': 999}

    return result


# Primary modifier: hemodynamic status classification function
def KTAS_hemodynamic(
    *,
    SBP: int | None = None,
) -> dict:

    # Age 15 or older
    modifiers = json_KTAS_adult['first_order']['혈역학적 상태']['modifiers']

    if SBP == None or SBP < 0:
        result = {'modifier': "확인불가", 'KTAS_level': 777}
    else:
        try:
            if SBP <= 70:
                result = modifiers[0] # Level 1
            elif SBP > 70 and SBP <= 80:
                result = modifiers[1] # Level 2
            elif SBP > 80 and SBP <= 100:
                result = modifiers[2] # Level 3
            else: # Normal
                result = {'modifier': "해당없음", 'KTAS_level': 888}

        except TypeError: # Error
            result = {'modifier': '매칭 오류. SBP 값이 int 타입인지 확인하세요', 'KTAS_level': 999}
        except Exception as e:
            result = {'modifier': e, 'KTAS_level': 999}

    return result

# Primary modifier: respiratory status classification function
def KTAS_respiratory(
    *,
    chief_complaint: list | None = None,
    date_of_visit = None,
    O2sat: int,
) -> dict:

    dyspnea_related_expressions = ['pnea', '호흡곤란', 'shortness of breath', '숨참', 'pneumonia', 'cough', 'asthma', 'respiratory', 'ventilation', 'desatu', 'hypoxia', 'wheeze', 'cough', 'tracheostomy (빠짐)', 'pleural effusion', 'pneumothorax', 'sputum', 'DOE']

    # Age 15 or older
    modifiers = json_KTAS_adult['first_order']['호흡 상태']['modifiers']

    # Distinguish acute from chronic in adults
    if chief_complaint == None:
        result = {'modifier': "확인불가", 'KTAS_level': 777}
        return result
    else:
        dyspnea_related_CC = [item for item in chief_complaint if any(k in item['주호소'].lower() for k in dyspnea_related_expressions)] # Check for chief complaints related to dyspnea
        if dyspnea_related_CC == []:
            result = {'modifier': "해당없음", 'KTAS_level': 888} # Skip classification if there is no chief complaint related to dyspnea
            return result
        else:
            try:
                index_date = parse_date(date_of_visit) # Visit date (form date)
                durations = [(index_date - parse_date(item['발현시기'])).days for item in dyspnea_related_CC] # Chief complaint onset
            except Exception as e:
                result = {'modifier': e, 'KTAS_level': 999}
                return result

            CC_duration = max(durations) # Duration
            if CC_duration < 56: # Distinguish acute from chronic using an 8-week (56-day) cutoff
                status = "acute"
            else: status = "chronic"

    # Classify oxygen saturation
    if O2sat == None or O2sat < 0:
        result = {'modifier': "확인불가", 'KTAS_level': 777}
    else:
        try:
            if O2sat < 90:
                if status == "acute":
                    result = modifiers[0]
                else:
                    result = modifiers[1]
            elif O2sat >= 90 and O2sat < 92:
                if status == "acute":
                    result = modifiers[1]
                else:
                    result = modifiers[2]
            elif O2sat >= 92 and O2sat <= 94:
                result = modifiers[2]
            else: # Normal
                result = {'modifier': "해당없음", 'KTAS_level': 888}

        except TypeError: # Error
            result = {'modifier': '매칭 오류. O2sat 값이 int 타입인지 확인하세요', 'KTAS_level': 999}
        except Exception as e:
            result = {'modifier': e, 'KTAS_level': 999}

    return result


# Primary modifier: pain classification function
def KTAS_pain(
    *,
    ktas_symptom: str | None = None,
    chief_complaint: list,
    date_of_visit,
    pain_scale: int,
) -> dict:

    # 1. Distinguish central from peripheral pain using the KTAS main symptom
    try:
        pain_origin = json_KTAS_adult['second_order'].get(ktas_symptom)['pain_origin']
    except Exception as e:
        result = {'modifier': e, 'KTAS_level': 999}
        return result

    # 2. Distinguish acute from chronic
    pain_related_expressions = ['pain', 'ache', '아프다', '아픔', '통증', 'soreness', 'heartburn', 'burning sense', '쓰림', 'tenderness', 'cramp', 'algia', '두통', '치통', '흉통', '복통', '관절통', '근육통', '신경통', '생리통', '산후통', '요통', '배뇨통', '월경통', 'discomfort', 'dysmenorrhea', 'dysuria'] # TODO: Organize the list of pain-related chief complaints in a separate file

    if chief_complaint == None:
        result = {'modifier': "확인불가", 'KTAS_level': 777}
        return result
    else:
        pain_related_CC = [item for item in chief_complaint if any(k in item['주호소'].lower() for k in pain_related_expressions)] # Check for pain-related chief complaints
        if pain_related_CC == []:
            result = {'modifier': "해당없음", 'KTAS_level': 888} # Skip classification if there is no pain-related chief complaint
            return result
        else:
            try:
                index_date = parse_date(date_of_visit) # Visit date (form date)
                durations = [(index_date - parse_date(item['발현시기'])).days for item in pain_related_CC] # Chief complaint onset
            except Exception as e:
                result = {'modifier': e, 'KTAS_level': 999}
                return result

            CC_duration = max(durations) # Duration
            if CC_duration < 30: # Distinguish acute from chronic using a 30-day cutoff
                status = "acute"
            else: status = "chronic"

    # 3. Classify severity
    if pain_scale == None or pain_scale > 10 or pain_scale < 0:
        severity = None
    else:
        try:
            if pain_scale <= 10 and pain_scale >= 8:
                severity = '중증'
            elif pain_scale <= 7 and pain_scale >= 4:
                severity = '중등도'
            elif pain_scale <= 3 and pain_scale >= 1:
                severity = '경증'
            elif pain_scale == 0:
                severity = '정상'

        except: # Error
            result = {'modifier': '매칭 오류. pain scale 값이 int 타입인지 확인하세요', 'KTAS_level': 999}
            return result

    try:
        # Adults
        modifiers = json_KTAS_adult['first_order']['통증']['modifiers']

        if pain_origin == None or severity == '정상': # Skip classification if the main symptom is unrelated to pain or the pain score is 0
            result = {'modifier': '해당없음', 'KTAS_level': 888}
        elif pain_origin != None and severity == None:
            result = {'modifier': '확인불가', 'KTAS_level': 777}
        else:
            if pain_origin == '중심성' and status == 'acute' and severity == '중증':
                result = modifiers[0]
            elif pain_origin == '중심성' and status == 'acute' and severity == '중등도':
                result = modifiers[1]
            elif pain_origin == '중심성' and status == 'acute' and severity == '경증':
                result = modifiers[2]
            elif pain_origin == '중심성' and status == 'chronic' and severity == '중증':
                result = modifiers[3]
            elif pain_origin == '중심성' and status == 'chronic' and severity == '중등도':
                result = modifiers[4]
            elif pain_origin == '중심성' and status == 'chronic' and severity == '경증':
                result = modifiers[5]
            elif pain_origin == '말초성' and status == 'acute' and severity == '중증':
                result = modifiers[6]
            elif pain_origin == '말초성' and status == 'acute' and severity == '중등도':
                result = modifiers[7]
            elif pain_origin == '말초성' and status == 'acute' and severity == '경증':
                result = modifiers[8]
            elif pain_origin == '말초성' and status == 'chronic' and severity == '중증':
                result = modifiers[9]
            elif pain_origin == '말초성' and status == 'chronic' and severity != '중증':
                result = modifiers[10]

    except Exception as e: # Error
        result = {'modifier': e, 'KTAS_level': 999}

    return result


# ==================================================================================================

# ========================================== LLM pipeline module =======================================

# Parse modifiers
def parse_modifiers(
    first_order_categories: list | None = None,
    ktas_symptom: str | list | None = None
):
    modifiers = {'first_order': {}, 'second_order': {}}
    if first_order_categories:
        for c in first_order_categories:
            if c == '열': c = '체온 / 패혈증' # Use the guideline category name
            modifiers['first_order'][c] = json_KTAS_adult['first_order'][c]
    if type(ktas_symptom) == str:
        modifiers['second_order'][ktas_symptom] = json_KTAS_adult['second_order'][ktas_symptom]['modifiers']
    elif type(ktas_symptom) == list:
        for s in ktas_symptom: modifiers['second_order'][s] = json_KTAS_adult['second_order'][s]['modifiers']

    return modifiers

# LLM pipeline
async def KTAS_llm_pipeline(
    *,
    triage_note: str,
    first_order_categories: list | None = None, # Primary modifier category to classify.
    ktas_symptom: str | list | None = None, # Return value of classify_symptom. Required for secondary modifier classification
    system_message: str = "",
    human_message: str = "",
    llm_token_probs:bool = False,
    timeout:int = None
) -> dict:
    """Prompt using the condition and modifier list.
    Select the prompt from 'model_prompts.csv' and pass it in.
    Select the categories to classify (temperature / sepsis, bleeding disorders, mechanism of injury, secondary modifiers). All four can be classified simultaneously."""

    # Modifier list
    if type(ktas_symptom) == str or type(ktas_symptom) == list:
        modifiers = parse_modifiers(first_order_categories, ktas_symptom)
    else: # Error
        result = {'modifier': 'symptom 에러', 'KTAS_level': 999}
        return 'symptom 에러', 'symptom 에러', result

    # prompt
    messages = [
        {"role": "system", "content": system_message.format(modifiers = modifiers)},
        {"role": "user", "content": human_message.format(condition=triage_note)},
    ]

    # model inference
    if llm_token_probs == True: top_logprobs = 5
    else: top_logprobs = None
    try:
        response = await client.chat.completions.create(
            model = os.environ['LLM_MODEL'], # medgemma-27b-text-it, Qwen3.8-27B
            # extra_body={ # remove when not using Qwen3.8-27B
            #     "chat_template_kwargs": {
            #     "enable_thinking": False
            #     }
            # },
            messages = messages,
            temperature = 0,
            logprobs = llm_token_probs,
            top_logprobs = top_logprobs,
            timeout = timeout,
        )
        output = response.choices[0].message.content
        if llm_token_probs == True: token_probs = response.choices[0].logprobs.content
        else:token_probs = None

    except Exception as e: # Error
        output = e
        token_probs = e

    try:
        result = extract_json(output) # Extract JSON
    except Exception as e:
        result = {'modifier': e, 'KTAS_level': 999}

    return output, token_probs, result


# ==================================================================================================

# ======================================== Postprocessing module =====================================

# Result comparison function (select the most severe result)
def highest_acuity(candidates: list):
    result = min(
        candidates,
          key = lambda x: x['KTAS_level'], # Compare KTAS_level values
    ) # If multiple values are equal, prioritize elements from first to last

    return result

# Final main symptom selection
def get_final_symptom(ktas_symptom, ktas_llm_result):
    modifiers = parse_modifiers(None, ktas_symptom) # Parse modifiers corresponding to the main symptom
    final_symptom = None
    for s, items in modifiers['second_order'].items():
        if items:
            for m in items:
                if ktas_llm_result['modifier'] == m['modifier']:
                    final_symptom = s
                    break
        else: pass
    if final_symptom == None:
        final_symptom = ktas_symptom[0]

    return final_symptom

# ==================================================================================================

# ======================================== Integrated pipeline =====================================

# LLM + Rule-based (rule for preventing under triage)
async def integrated_pipeline(
    triage_note_X: str,
    prompt_symptom: dict,
    prompt_ktas: dict,
    llm_token_probs: bool = False,
    timeout: int = None
) -> dict:
    """
    Prompt structure:
    {
        "system_message": system_message,
        "human_message"" human_message
    }
    """

    # Symptom classification
    symptom_llm_output, symptom_token_probs, symptom_result = await symptom_classification(
        chief_complaint=triage_note_X['주호소'],
        additional_notes=triage_note_X['비고'],
        system_message=prompt_symptom['system_message'],
        human_message=prompt_symptom['human_message'],
        llm_token_probs=llm_token_probs,
        timeout=timeout,
    )

    ktas_symptom = symptom_check(symptom_result)

    # LLM pipeline
    ktas_llm_output, ktas_token_probs, ktas_llm_result = await KTAS_llm_pipeline(triage_note=triage_note_X,
                                                                             first_order_categories=['의식수준', '통증', '혈역학적 상태', '호흡 상태', '열', '출혈성 질환', '사고기전'],
                                                                             ktas_symptom=ktas_symptom,
                                                                             system_message=prompt_ktas['system_message'],
                                                                             human_message=prompt_ktas['human_message'],
                                                                             llm_token_probs = llm_token_probs,
                                                                             timeout=timeout)

    # Final symptom
    if type(ktas_symptom) == str:
        final_symptom = ktas_symptom
    elif type(ktas_symptom) == list:
        final_symptom = get_final_symptom(ktas_symptom, ktas_llm_result)
    else: # Error
        final_symptom = 'symptom 에러'

    # Rule-based
    ktas_loc = KTAS_LOC(triage_note_X['LOC']) # Level of consciousness
    ktas_hemodynamic = KTAS_hemodynamic(SBP=triage_note_X['SBP']) # Hemodynamic status
    ktas_respiratory = KTAS_respiratory(
        chief_complaint=triage_note_X['주호소'],
        date_of_visit=triage_note_X['서식일자'],
        O2sat=triage_note_X['O2Sat'],
    ) # Respiratory status

    # Rule-based (pain)
    ktas_pain = KTAS_pain(
        ktas_symptom=final_symptom,
        chief_complaint=triage_note_X['주호소'],
        date_of_visit=triage_note_X['서식일자'],
        pain_scale=triage_note_X['pain_scale'],
    ) # Pain

    # Final rule-based selection
    rule_based_candidates = [ktas_loc,
                          ktas_hemodynamic,
                          ktas_respiratory,
                          ktas_pain]
    rule_based_result = highest_acuity(rule_based_candidates)

    # Final result
    symptom = {'symptom': final_symptom}
    final_result = highest_acuity([rule_based_result, ktas_llm_result])
    final_result = symptom | final_result

    return {
        "symptom": {
            "llm_output": symptom_llm_output,
            "token_probs": symptom_token_probs,
            "llm_result": symptom_result, # LLM result
            "retrieved": ktas_symptom # Vector DB search to account for typos, spacing, etc.
        },
        "ktas_rule_based": {
            "loc": ktas_loc,
            "hemodynamic": ktas_hemodynamic,
            "respiratory": ktas_respiratory,
            "pain": ktas_pain,
            "result": rule_based_result
        },
        "ktas_llm_based": {
            "llm_output": ktas_llm_output,
            "token_probs": ktas_token_probs,
            "llm_result": ktas_llm_result
        },
        "final_result": final_result
    }


# No rules. Only LLM
async def no_rule_pipeline(
    triage_note_X: str,
    prompt_symptom: dict,
    prompt_ktas: dict,
    llm_token_probs: bool = False,
    timeout: int = None
) -> dict:
    # Symptom classification
    symptom_llm_output, symptom_token_probs, symptom_result = await symptom_classification(
        chief_complaint=triage_note_X['주호소'],
        additional_notes=triage_note_X['비고'],
        system_message=prompt_symptom['system_message'],
        human_message=prompt_symptom['human_message'],
        llm_token_probs=llm_token_probs,
        timeout=timeout,
    )

    ktas_symptom = symptom_check(symptom_result)

    # LLM pipeline
    ktas_llm_output, ktas_token_probs, ktas_llm_result = await KTAS_llm_pipeline(triage_note=triage_note_X,
                                                                             first_order_categories=['의식수준', '통증', '혈역학적 상태', '호흡 상태', '열', '출혈성 질환', '사고기전'],
                                                                             ktas_symptom=ktas_symptom,
                                                                             system_message=prompt_ktas['system_message'],
                                                                             human_message=prompt_ktas['human_message'],
                                                                             llm_token_probs = llm_token_probs,
                                                                             timeout=timeout)

    # Final symptom
    if type(ktas_symptom) == str:
        final_symptom = ktas_symptom
    elif type(ktas_symptom) == list:
        final_symptom = get_final_symptom(ktas_symptom, ktas_llm_result)
    else: # Error
        final_symptom = 'symptom 에러'

    # Final result
    symptom = {'symptom': final_symptom}
    final_result = symptom | ktas_llm_result

    return {
        "symptom": {
            "llm_output": symptom_llm_output,
            "token_probs": symptom_token_probs,
            "llm_result": symptom_result, # LLM result
            "retrieved": ktas_symptom # Vector DB search to account for typos, spacing, etc.
        },
        "ktas_llm_based": {
            "llm_output": ktas_llm_output,
            "token_probs": ktas_token_probs,
            "llm_result": ktas_llm_result
        },
        "final_result": final_result
    }
