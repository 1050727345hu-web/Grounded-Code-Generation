import json
import os


def decouple_question_schema(datasets: list[dict], db_root_path: str):
    question_id_list = []
    question_list = []
    db_path_list = []
    knowledge_list = []
    gold_code_list = []

    for data in datasets:
        question_id_list.append(data['question_id'])
        question_list.append(data['question'])
        db_path_list.append(f"{db_root_path}{data['db_id']}/")

        g_code = data.get('code')
        if isinstance(g_code, list):
            g_code = g_code[0]
        gold_code_list.append(str(g_code))

        evidence = data.get('evidence', '')
        verified_knowledge = data.get('verified_knowledge', '')
        combined_knowledge = []
        if evidence:
            combined_knowledge.append(f"Evidence: {evidence}")
        if verified_knowledge:
            combined_knowledge.append(f"Verified Knowledge: {verified_knowledge}")
        knowledge_list.append(" | ".join(combined_knowledge) if combined_knowledge else "")

    return question_id_list, question_list, db_path_list, knowledge_list, gold_code_list


def generate_code_file(code_list: list, output_path: str | None = None):
    if output_path:
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        with open(output_path, 'w', encoding='utf-8') as file:
            json.dump(code_list, file, indent=4, ensure_ascii=False)
    return code_list
