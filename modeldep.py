import re, os, mlflow, requests,json
from databricks import sql

class ServerlessEmailEscalationEndpoint(mlflow.pyfunc.PythonModel):
    
    def load_context(self, context):
        self.server_hostname = os.environ.get("DATABRICKS_HOST_NAME")  # e.g., adb-xxxx.azuredatabricks.net
        self.http_path = os.environ.get("DATABRICKS_HTTP_PATH")        # SQL Warehouse HTTP Path
        self.access_token = os.environ.get("DATABRICKS_TOKEN")          # PAT or Service Principal Token
        #print("-----------",self.server_hostname)

    def clean_and_split_email(self, raw_text: str) -> list:
        """Cleans Power Automate's 80-char wrappers and returns single statements."""
        if not raw_text:
            return []
        
        # Remove trailing signatures and inline image attachments
        cleaned = re.sub(r'--+.*', '', raw_text, flags=re.DOTALL)
        cleaned = re.sub(r'\[cid:[^\]]+\]', '', cleaned)
        
        # Remove artificial mid-sentence newlines (\n)
        cleaned = re.sub(r'(?<=[a-zA-Z0-9,\s])\n(?=[a-zA-Z0-9])', ' ', cleaned)
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        
        # Split sentences via punctuation lookahead
        statements = re.split(r'(?<=[.!?])\s+', cleaned)
        return [s for s in statements if len(s.split()) > 3]

    def get_native_sentiment(self, statement: str) -> str:
        #try:
            safe_statement = statement.replace("'", "''")
            query = f"SELECT ai_analyze_sentiment('{safe_statement}') AS sentiment;"
            with sql.connect(server_hostname=self.server_hostname, http_path=self.http_path, access_token=self.access_token) as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query)
                    result = cursor.fetchone()
                    return result["sentiment"].strip().lower() if result else "neutral"
        #except Exception:
        #    return "neutral"

    def fetch_case_metadata(self, case_number: str) -> dict:
        """
        Queries your live Databricks SQL Table to pull case tracking metrics.
        """
        # Change this target string path to point to your exact Unity Catalog table
        query = """SELECT risk_score, SRAgeScore, OscilatingScore, CollabsScore, InteractionsScore, HomegrownScore, SROwnersScore, IdlenessScore, EscalatedScore, (case when IsS500Program7 = 1 then "Yes" else "No" end) IsS500Program, (case when IsAzureACEProgram8 = 1 then "Yes" else "No" end) IsAzureACEProgram,ReopenScore FROM cat26112024.default.dbcases_final WHERE SRNumber0 = :case_num limit 1"""

        fallback = {
            "risk_score": "N/A", "SRAgeScore": "N/A", "OscilatingScore": "N/A",
            "CollabsScore": "N/A", "InteractionsScore": "N/A", "HomegrownScore": "N/A", 
            "SROwnersScore": "N/A", "IdlenessScore": "N/A", "EscalatedScore": "N/A", 
            "IsS500Program": "N/A", "IsAzureACEProgram": "N/A", "ReopenScore": "N/A"
        }

        clean_case_num = str(case_number).strip()
        if not clean_case_num or clean_case_num == "" or clean_case_num.lower() == "nan":
            return fallback
        
        with sql.connect(server_hostname=self.server_hostname, http_path=self.http_path, access_token=self.access_token) as conn:
            with conn.cursor() as cursor:
                cursor.execute(query, {"case_num": clean_case_num})
                result = cursor.fetchone()

                if result:
                    return {
                        "risk_score":str(result[0]),
                        "SRAgeScore":str(result[1]),
                        "OscilatingScore": str(result[2]),
                        "CollabsScore": str(result[3]),
                        "InteractionsScore": str(result[4]),
                        "HomegrownScore": str(result[5]),
                        "SROwnersScore": str(result[6]),
                        "IdlenessScore": str(result[7]),
                        "EscalatedScore": str(result[8]),
                        "IsS500Program": str(result[9]),
                        "IsAzureACEProgram": str(result[10]), "ReopenScore": str(result[11])
                    }
            return fallback

    def generate_escalation_mail(self, negative_statements: list, raw_text: str) -> dict:
        """
        Forces the LLM to return ONLY raw data structured as a JSON block.
        Bypasses HTML layout strings entirely to minimize token costs and latency.
        """
        statements_summary = "; ".join(negative_statements)
        #print(statements_summary)
        #prompt = (
        #    f"Analyze the following email text and perform three tasks:\n"
        #    f"1. Extract the Customer Name. If not found, use 'N/A'.\n"
        #    f"2. Strip out all PII like exact user emailIds, phone numbers, addresses, SSNs, financial info, and signatures. Keep the customer name.\n\n"
        #    f"3. Need an escalation mail using Email Text to alert support teams.\n"
        #    f"Return raw JSON with 2 values - customer name and escalation mail text. Do not include markdown code fences (like ```json), conversational text, or formatting wrappers.\n\n\n"
        #    f"Email Text: {statements_summary}"
        #)

        prompt = (
            f"Analyze the following email text and perform three tasks:\n"
            f"1. Extract the Customer Name. If not found, use 'N/A'.\n"
            f"2. Strip out all PII like exact user emailIds, phone numbers, addresses, SSNs, financial info, and signatures. Keep the customer name.\n\n"
            f"3. **Draft a brand new, formal corporate escalation email from scratch based on the situation described in the Email Text to alert support teams. Make it professional, urgent, and clear.**\n"
            f"Return raw JSON with 2 values - customer name and escalation mail text, only the body. No salutation or greetings. Do not include markdown code fences (like ```json), conversational text, or formatting wrappers.\n\n\n"
            f"Email Text: {statements_summary}"
        )
        
        query = "SELECT ai_query('databricks-meta-llama-3-3-70b-instruct', :prompt) AS raw_llm_json;"
        #print(prompt)
        #print(query)
        try:
            with sql.connect(server_hostname=self.server_hostname, http_path=self.http_path, access_token=self.access_token) as conn:
                with conn.cursor() as cursor:
                    cursor.execute(query, {"prompt": prompt})
                    result = cursor.fetchone()
                    print(result)
                    if result and result[0]:
                        return json.loads(result[0].strip())
            return {"customer_name": "Unknown Customer", "scrubbed_text": "Error: Empty response."}
        except Exception as e:
            return {"customer_name": "Unknown Customer", "scrubbed_text": f"Extraction failure: {str(e)}"}


    def predict(self, context, model_input):
        records = model_input.to_dict(orient="records") if hasattr(model_input, 'to_dict') else model_input
        results = []
        
        for record in records:
            raw_email = record.get("email_content", "")
            case_num = record.get("case_number", "") # Passed from Power Automate
            
            # Step 1: Extract real metrics directly from Databricks tables
            db_metadata = self.fetch_case_metadata(case_num)
            #print(db_metadata)
            # Step 2: Evaluate statement components
            statements = self.clean_and_split_email(raw_email)
            negative_found = []
            
            for statement in statements:
                sentiment = self.get_native_sentiment(statement)
                if "negative" in sentiment:
                    negative_found.append(statement)
            
            # Step 3: Bundle everything together to send back to Power Automate
            if negative_found:
                extraction_data = self.generate_escalation_mail(negative_found, raw_email)
                #print(extraction_data)
                results.append({
                    "status": "escalation_required",
                    "case_number": case_num,
                    "customer_name": extraction_data.get("customer_name", "Unknown Customer"),
                    "scrubbed_text": extraction_data.get("escalation_email", "No content."),
                    "negative_statements": ", ".join(negative_found),
                    # Appending database data variables directly
                    "risk_score": db_metadata["risk_score"],
                    "sr_age_score": db_metadata["SRAgeScore"],
                    "oscilating_score": db_metadata["OscilatingScore"],
                    "collabs_score": db_metadata["CollabsScore"],
                    "interactions_score": db_metadata["InteractionsScore"],
                    "homegrown_score": db_metadata["HomegrownScore"],
                    "sr_owner_score": db_metadata["SROwnersScore"],
                    "idleness_score": db_metadata["IdlenessScore"],
                    "escalated_score": db_metadata["EscalatedScore"],
                    "is_s500_program": db_metadata["IsS500Program"],
                    "is_azure_ace_program": db_metadata["IsAzureACEProgram"],
                    "sr_reopen_score":db_metadata["ReopenScore"]
                })
            else:
                results.append({
                    "status": "normal",
                    "case_number": case_num,
                    "customer_name": "N/A",
                    "scrubbed_text": "No escalation required.",
                    "negative_statements": "",
                    "risk_score": db_metadata.get("risk_score", "N/A"),
                    "sr_age_score": db_metadata.get("SRAgeScore", "N/A"),
                    "oscilating_score": db_metadata.get("OscilatingScore", "N/A"),
                    "collabs_score": db_metadata.get("CollabsScore", "N/A"),
                    "interactions_score": db_metadata.get("InteractionsScore", "N/A"),
                    "homegrown_score": db_metadata.get("HomegrownScore", "N/A"),
                    "sr_owner_score": db_metadata.get("SROwnersScore", "N/A"),
                    "idleness_score": db_metadata.get("IdlenessScore", "N/A"),
                    "escalated_score": db_metadata.get("EscalatedScore", "N/A"),
                    "is_s500_program": db_metadata.get("IsS500Program", "N/A"),
                    "is_azure_ace_program": db_metadata.get("IsAzureACEProgram", "N/A"),
                    "sr_reopen_score":db_metadata.get("ReopenScore","N/A")
                })
                
        return results