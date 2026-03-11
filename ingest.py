import os
import json
import uuid
import tiktoken
import numpy as np
from typing import List, Dict, Optional
from dotenv import load_dotenv
from google import genai

# Load environment variables
load_dotenv()

# --- CONFIGURATION ---
MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_MODEL = "gemini-embedding-001"
TOKEN_LIMIT = 8192 
OVERLAP_TOKENS = 800
ENCODING_NAME = "cl100k_base"

# Tiered Thresholds for Semantic Reconciliation
AUTO_MATCH_THRESHOLD = 0.85     
REFLECTIVE_THRESHOLD = 0.60      
DUPLICATE_ISSUE_THRESHOLD = 0.85  # Threshold to identify if an issue is already stored

# Knowledge Base Directory Structure
PAIR_STORE_DIR = "pair_store"
PAIR_EMBED_DIR = "pair_store_embedding""""  """
DANGLING_STORE_DIR = "dangling_issue_store"
DANGLING_EMBED_DIR = "dangling_issue_store_embedding"

client = genai.Client()

# --- PROMPTS ---

EXTRACT_PROMPT = """
You are a technical knowledge base extractor. Your goal is to extract issues and resolutions from chat logs with MAXIMUM technical detail.

STRICT REQUIREMENTS:
1. FORMAT: Return ONLY a JSON object:
   {
     "pairs": [{"issue": "...", "resolution": "..."}],
     "dangling": {"issues": ["..."], "solutions": ["..."]}
   }
2. SEMANTIC GROUPING: If multiple messages or symptoms relate to the same root cause (e.g., a SocketTimeout and high latency on the same server), GROUP THEM into one single, detailed issue entry. Do not create separate entries for symptoms of the same event.
3. DETAIL: Preserve stack traces, job names, server IDs, and error codes verbatim.
4. CONTEXT: Ensure the 'issue' describes the problem environment.
5. DANGLING: 
   - 'issues' are problems without a clear solution in this block.
   - 'solutions' are fixes without a clear problem context in this block.
"""

VERIFY_MATCH_PROMPT = """
TECHNICAL AUDIT:
You are an expert system verifying if a orphaned technical solution matches a dangling issue.

ISSUE:
{issue_text}

PROPOSED SOLUTION:
{solution_text}

Does this solution specifically address and solve the problem described in the issue? 
Analyze job names, error codes, and technical logic.

Return ONLY a JSON object:
{{
  "match": true/false,
  "reason": "Brief technical explanation of why they match or do not match."
}}
"""

# --- UTILITY FUNCTIONS ---

def get_token_count(text: str) -> int:
    encoding = tiktoken.get_encoding(ENCODING_NAME)
    return len(encoding.encode(text))

def split_into_chunks(text: str, limit: int, overlap: int) -> List[str]:
    encoding = tiktoken.get_encoding(ENCODING_NAME)
    tokens = encoding.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + limit
        chunks.append(encoding.decode(tokens[start:end]))
        if end >= len(tokens): break
        start = end - overlap
    return chunks

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def get_embedding(text: str) -> np.ndarray:
    try:
        result = client.models.embed_content(model=EMBEDDING_MODEL, contents=text)
        return np.array(result.embeddings[0].values)
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return np.zeros(768) 

def confirm_match_with_llm(issue: str, solution: str) -> bool:
    prompt = VERIFY_MATCH_PROMPT.format(issue_text=issue, solution_text=solution)
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={"response_mime_type": "application/json"}
        )
        data = json.loads(response.text)
        print(f"Audit Result: {data.get('match')} - {data.get('reason')}")
        return data.get("match", False)
    except Exception as e:
        print(f"Audit failed: {e}")
        return False

def save_resolved_pair(issue: str, resolution: str):
    file_uuid = str(uuid.uuid4())
    full_text = f"### ISSUE ###\n{issue.strip()}\n\n### RESOLUTION ###\n{resolution.strip()}"
    with open(os.path.join(PAIR_STORE_DIR, f"{file_uuid}.txt"), 'w', encoding='utf-8') as f:
        f.write(full_text)
    np.save(os.path.join(PAIR_EMBED_DIR, f"{file_uuid}.npy"), get_embedding(full_text))
    print(f"Stored resolved pair: {file_uuid}")

def reconcile_dangling_solution(solution_text: str):
    sol_embed = get_embedding(solution_text)
    best_match_id = None
    highest_score = -1

    if not os.path.exists(DANGLING_EMBED_DIR) or not os.listdir(DANGLING_EMBED_DIR):
        return None

    for filename in os.listdir(DANGLING_EMBED_DIR):
        if filename.endswith(".npy"):
            issue_id = filename.replace(".npy", "")
            issue_embed = np.load(os.path.join(DANGLING_EMBED_DIR, filename))
            score = cosine_similarity(sol_embed, issue_embed)
            if score > highest_score:
                highest_score = score
                best_match_id = issue_id

    if highest_score >= AUTO_MATCH_THRESHOLD:
        print(f"Auto-match detected (Score: {highest_score:.4f})")
        return best_match_id
    elif highest_score >= REFLECTIVE_THRESHOLD:
        print(f"Low confidence (Score: {highest_score:.4f}). Triggering Audit...")
        with open(os.path.join(DANGLING_STORE_DIR, f"{best_match_id}.txt"), 'r') as f:
            issue_text = f.read()
        if confirm_match_with_llm(issue_text, solution_text):
            return best_match_id
    else:
        print(f"Below low-confidence score: {highest_score:.4f}")
    return None

def is_issue_duplicate(new_issue_text: str) -> bool:
    """Checks if a similar issue already exists in the dangling store."""
    new_embed = get_embedding(new_issue_text)
    
    if not os.path.exists(DANGLING_EMBED_DIR) or not os.listdir(DANGLING_EMBED_DIR):
        return False

    for filename in os.listdir(DANGLING_EMBED_DIR):
        if filename.endswith(".npy"):
            existing_embed = np.load(os.path.join(DANGLING_EMBED_DIR, filename))
            score = cosine_similarity(new_embed, existing_embed)
            if score >= DUPLICATE_ISSUE_THRESHOLD:
                print(f"Duplicate issue detected (Score: {score:.4f}). Skipping store.")
                return True
    return False

def save_to_kb(extracted_data: Dict):
    """Saves data, prevents duplicates, and reconciles solutions BEFORE adding new dangling issues."""
    for d in [PAIR_STORE_DIR, PAIR_EMBED_DIR, DANGLING_STORE_DIR, DANGLING_EMBED_DIR]:
        os.makedirs(d, exist_ok=True)

    # 1. Direct pairs found by Gemini (No change here)
    for pair in extracted_data.get("pairs", []):
        save_resolved_pair(pair['issue'], pair['resolution'])

    # 2. Matchmaker for dangling solutions (The Reconciliation Step)
    # IMPORTANT: We do this BEFORE adding new dangling issues from this chunk
    # to avoid matching a solution to an issue that just arrived in the same chunk.
    for solution in extracted_data.get("dangling", {}).get("solutions", []):
        matched_issue_id = reconcile_dangling_solution(solution)
        
        if matched_issue_id:
            issue_file_path = os.path.join(DANGLING_STORE_DIR, f"{matched_issue_id}.txt")
            with open(issue_file_path, 'r', encoding='utf-8') as f:
                issue_text = f.read()
            
            save_resolved_pair(issue_text, solution)
            
            # Cleanup only if it was an EXISTING dangling issue
            os.remove(issue_file_path)
            os.remove(os.path.join(DANGLING_EMBED_DIR, f"{matched_issue_id}.npy"))
            print(f"CLEANUP: Removed resolved issue {matched_issue_id} from dangling store.")
        else:
            print("Solution remains dangling: No viable match found in existing KB.")

    # 3. Store new dangling issues with deduplication check
    # We do this LAST so these issues are only available for matching in the NEXT chunk/run.
    for issue in extracted_data.get("dangling", {}).get("issues", []):
        if not is_issue_duplicate(issue):
            issue_uuid = str(uuid.uuid4())
            with open(os.path.join(DANGLING_STORE_DIR, f"{issue_uuid}.txt"), 'w', encoding='utf-8') as f:
                f.write(issue.strip())
            np.save(os.path.join(DANGLING_EMBED_DIR, f"{issue_uuid}.npy"), get_embedding(issue))
            print(f"Stored new dangling issue: {issue_uuid}")

def process_chat(raw_chat_file_path: str):
    if not os.path.exists(raw_chat_file_path): return
    with open(raw_chat_file_path, 'r', encoding='utf-8') as f: content = f.read()
    
    chunks = split_into_chunks(content, TOKEN_LIMIT, OVERLAP_TOKENS)
    print(f"Processing {len(chunks)} chunks...")

    for i, chunk in enumerate(chunks):
        print(f"--- Chunk {i+1} ---")
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=f"{EXTRACT_PROMPT}\n\nCHAT:\n{chunk}",
                config={"response_mime_type": "application/json"}
            )
            save_to_kb(json.loads(response.text))
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    CHAT_FILE = "/home/suub/IdeaProjects/chat-KB/chats/enterprise_chat_20250311.txt"
    process_chat(CHAT_FILE)