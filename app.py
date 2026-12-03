import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# 1. Initialize FastAPI
app = FastAPI(
    title="RiskServe-API (CredShield Loan Scoring)",
    description="Real-time retail & MSME loan approval prediction service.",
    version="1.2.0"
)

# 2. Load the saved ML Pipeline once at startup
model = joblib.load("credshield_model.joblib")
DECISION_THRESHOLD = 0.60

# 3. Input schema for API / Swagger UI
class LoanApplication(BaseModel):
    Gender: str = "Male"
    Married: str = "Yes"
    Dependents: str = "0"
    Education: str = "Graduate"
    Self_Employed: str = "No"
    ApplicantIncome: float = 5000.0
    CoapplicantIncome: float = 1500.0
    LoanAmount: float = 130.0
    Loan_Amount_Term: float = 360.0
    Credit_History: float = 1.0
    Property_Area: str = "Urban"

# 4. Customer-Friendly Loan Application Form
@app.get("/", response_class=HTMLResponse)
def loan_application_form():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>CredShield Loan Eligibility Checker</title>
        <style>
            body { font-family: 'Segoe UI', Arial, sans-serif; background: #f1f5f9; display: flex; justify-content: center; padding: 30px; }
            .card { background: white; padding: 30px 35px; border-radius: 12px; border-top: 5px solid #2563eb; box-shadow: 0 4px 20px rgba(0,0,0,0.08); width: 100%; max-width: 540px; }
            h2 { margin-top: 0; color: #0f172a; text-align: center; margin-bottom: 6px; }
            p.sub { text-align: center; color: #64748b; font-size: 14px; margin-top: 0; margin-bottom: 24px; }
            .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
            label { display: block; font-size: 13px; font-weight: 600; color: #334155; margin-bottom: 5px; }
            select, input { width: 100%; padding: 9px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 14px; box-sizing: border-box; background: #fff; }
            select:focus, input:focus { outline: none; border-color: #2563eb; }
            button { margin-top: 22px; width: 100%; padding: 12px; background: #2563eb; color: white; border: none; border-radius: 8px; font-size: 16px; font-weight: 600; cursor: pointer; }
            button:hover { background: #1d4ed8; }
            #result { margin-top: 20px; padding: 16px; border-radius: 8px; display: none; text-align: center; font-size: 16px; line-height: 1.5; }
            .approved { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
            .rejected { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
            .footer { margin-top: 18px; text-align: center; font-size: 12px; color: #94a3b8; }
        </style>
    </head>
    <body>
        <div class="card">
            <h2>CredShield Loan Eligibility</h2>
            <p class="sub">Enter applicant details below for instant eligibility check</p>
            <form id="loanForm">
                <div class="grid">
                    <div>
                        <label>Gender</label>
                        <select id="Gender">
                            <option value="Male">Male</option>
                            <option value="Female">Female</option>
                        </select>
                    </div>
                    <div>
                        <label>Married</label>
                        <select id="Married">
                            <option value="Yes">Yes</option>
                            <option value="No">No</option>
                        </select>
                    </div>
                    <div>
                        <label>Dependents</label>
                        <select id="Dependents">
                            <option value="0">0</option>
                            <option value="1">1</option>
                            <option value="2">2</option>
                            <option value="3+">3+</option>
                        </select>
                    </div>
                    <div>
                        <label>Education</label>
                        <select id="Education">
                            <option value="Graduate">Graduate</option>
                            <option value="Not Graduate">Not Graduate</option>
                        </select>
                    </div>
                    <div>
                        <label>Self Employed</label>
                        <select id="Self_Employed">
                            <option value="No">No (Salaried)</option>
                            <option value="Yes">Yes (Business / Self-Employed)</option>
                        </select>
                    </div>
                    <div>
                        <label>Credit History</label>
                        <select id="Credit_History">
                            <option value="1.0">Good (All Dues Paid on Time)</option>
                            <option value="0.0">Poor (Past Payment Defaults)</option>
                        </select>
                    </div>
                    <div>
                        <label>Property Area</label>
                        <select id="Property_Area">
                            <option value="Urban">Urban</option>
                            <option value="Semiurban">Semiurban</option>
                            <option value="Rural">Rural</option>
                        </select>
                    </div>
                    <div>
                        <label>Loan Term (Months)</label>
                        <select id="Loan_Amount_Term">
                            <option value="360.0">360 Months (30 Years)</option>
                            <option value="240.0">240 Months (20 Years)</option>
                            <option value="180.0">180 Months (15 Years)</option>
                            <option value="120.0">120 Months (10 Years)</option>
                        </select>
                    </div>
                    <div>
                        <label>Applicant Monthly Income (₹)</label>
                        <input type="number" id="ApplicantIncome" value="5000" required>
                    </div>
                    <div>
                        <label>Co-applicant Income (₹)</label>
                        <input type="number" id="CoapplicantIncome" value="1500" required>
                    </div>
                    <div style="grid-column: span 2;">
                        <label>Loan Amount Requested (₹ in Thousands)</label>
                        <input type="number" id="LoanAmount" value="130" required>
                    </div>
                </div>
                <button type="submit">Check Loan Eligibility</button>
            </form>
            <div id="result"></div>
            <div class="footer">Powered by CredShield ML Risk Engine</div>
        </div>

        <script>
            document.getElementById("loanForm").addEventListener("submit", async function(e) {
                e.preventDefault();
                const payload = {
                    Gender: document.getElementById("Gender").value,
                    Married: document.getElementById("Married").value,
                    Dependents: document.getElementById("Dependents").value,
                    Education: document.getElementById("Education").value,
                    Self_Employed: document.getElementById("Self_Employed").value,
                    ApplicantIncome: parseFloat(document.getElementById("ApplicantIncome").value),
                    CoapplicantIncome: parseFloat(document.getElementById("CoapplicantIncome").value),
                    LoanAmount: parseFloat(document.getElementById("LoanAmount").value),
                    Loan_Amount_Term: parseFloat(document.getElementById("Loan_Amount_Term").value),
                    Credit_History: parseFloat(document.getElementById("Credit_History").value),
                    Property_Area: document.getElementById("Property_Area").value
                };

                const res = await fetch("/predict", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                });
                const data = await res.json();

                const box = document.getElementById("result");
                box.style.display = "block";
                if (data.decision === "Approved") {
                    box.className = "approved";
                    box.innerHTML = `<strong>Loan Status: Approved</strong><br>
                                     Congratulations! Your profile meets our eligibility criteria.`;
                } else {
                    box.className = "rejected";
                    box.innerHTML = `<strong>Loan Status: Rejected</strong><br>
                                     Sorry, your profile does not meet current lending criteria.`;
                }
            });
        </script>
    </body>
    </html>
    """

# 5. Prediction API endpoint
@app.post("/predict")
def predict_loan(application: LoanApplication):
    input_df = pd.DataFrame([application.model_dump()])
    approval_prob = float(model.predict_proba(input_df)[0][1])
    decision = "Approved" if approval_prob >= DECISION_THRESHOLD else "Rejected"
    
    return {
        "decision": decision,
        "approval_probability": round(approval_prob, 4),
        "threshold_used": DECISION_THRESHOLD
    }
