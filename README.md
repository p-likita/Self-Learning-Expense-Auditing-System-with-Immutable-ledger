🛡️ ExpenseGuard — Smart Expense Fraud Detection System
ExpenseGuard is an intelligent system designed to detect fraudulent, duplicate, and suspicious expense claims in organizations using rule-based checks and AI-driven analysis.

🚀 Overview
Every large organization processes thousands of expense claims. Manual verification leads to:

❌ Duplicate invoices
❌ Fake vendors (ghost vendors)
❌ Expense splitting to bypass approval limits
❌ Human errors
ExpenseGuard solves this using automation + intelligence.

🧠 Key Features
🔍 Fraud Detection Engine
Detects duplicate invoices
Identifies suspicious patterns
Flags split expenses
Detects abnormal claim amounts
🤖 AI-Powered Insights
Uses LLM (Claude/OpenAI) for:

Natural language explanation of fraud
Risk scoring
Smart summaries
📊 Dashboard
Real-time expense monitoring
Fraud alerts visualization
Risk analytics
⚡ Real-Time Processing
Processes incoming claims instantly
Sends alerts for high-risk transactions
🗂️ Expense Management
Upload and validate invoices
Vendor tracking
Claim history analysis
🏗️ Architecture
Frontend (React / Dashboard)
        ↓
Backend (Spring Boot / Node)
        ↓
Fraud Detection Engine
        ↓
Database (MySQL / MongoDB)
        ↓
AI Service (Claude / OpenAI)
⚙️ Tech Stack
Frontend
React / Vite
Tailwind / CSS
Chart libraries
Backend
Spring Boot / Node.js
REST APIs
Database
MySQL / MongoDB
AI Integration
Claude API / OpenAI
Optional
Redis (caching)
WebSockets (real-time alerts)
📦 Installation
1️⃣ Clone Repository
git clone https://github.com/your-username/expenseguard.git
cd expenseguard
2️⃣ Backend Setup
cd backend

# Install dependencies
mvn install   # or npm install

# Run server
mvn spring-boot:run
# OR
npm start
3️⃣ Frontend Setup
cd frontend

npm install
npm run dev
🔑 Environment Variables
Create .env file:

DB_URL=your_database_url
DB_USERNAME=root
DB_PASSWORD=your_password

AI_API_KEY=your_api_key
JWT_SECRET=your_secret
📡 API Endpoints
Auth
POST /api/auth/register
POST /api/auth/login
Expenses
POST /api/expenses/upload
GET  /api/expenses/all
Fraud Detection
GET /api/fraud/check/{expenseId}
GET /api/fraud/report
🧪 Fraud Detection Logic
ExpenseGuard uses:

Rule-Based Checks
Same invoice number → 🚨 duplicate
Same vendor + same amount → ⚠️ suspicious
Split transactions → 🚨 fraud
AI-Based Analysis
Pattern recognition
Risk scoring
Explanation generation
📊 Example Output
{
  "expenseId": "EXP123",
  "riskScore": 87,
  "status": "High Risk",
  "reason": "Duplicate invoice detected with same vendor and amount."
}
🎯 Use Cases
Corporate expense management
Banking fraud detection
Auditing systems
Government expense monitoring
🔮 Future Improvements
🔗 Blockchain invoice verification
📱 Mobile app
🤖 Advanced ML models
📈 Predictive fraud analytics
👨‍💻 Author
Built by Dhairya 🚀 B.Tech Final Year Project

⭐ Why This Project Matters
Real-world problem
Combines AI + Backend + Data Engineering
Strong resume/project value
Industry-relevant (FinTech / AuditTech)
