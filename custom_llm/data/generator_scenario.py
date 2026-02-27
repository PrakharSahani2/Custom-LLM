#used to make the dataset of scenarios for training the LLM. Generates random user interaction scenarios with various fields and actions.

import random
from datetime import datetime, timedelta

# -----------------------------
# MASTER FIELD LIST
# -----------------------------
fields = [
    "name", "email", "phone", "age", "dob", "nationality", "marital_status",
    "address", "city", "state", "pincode", "country", "linkedin", "portfolio",
    "gender", "position", "experience_years", "annual_income",
    "highest_qualification", "notice_period", "current_company", "skills"
]

# -----------------------------
# DATA POOLS
# -----------------------------
names = ["Mukesh", "Rahul", "Amit", "Priya", "Sneha", "Rohit", "Neha", "Karan", "Anjali", "Vikas","Keshav","Sonal","Aditya","Pooja","Manish","Divya","Suresh","Anita","Rakesh","Shivani","Nikhil" ,"Riya","Sanjay","Meera","Ashish","Kavita","Vijay","Anu","Sandeep","Shweta","Gaurav" ,"Pawan","Ritu","Deepak","Sonal","Kunal","Anushka","Raghav","Simran","Pranav","Neetu"    ,"Satyam","Aishwarya","Harsh","Mansi","Siddharth","Shivani","Karan","Anjali","Vikas","Keshav"   ,"Sonal","Aditya","Pooja","Manish","Divya","Suresh","Anita","Rakesh","Shivani","Nikhil" ,"Riya","Sanjay","Meera","Ashish","Kavita","Vijay","Anu","Sandeep","Shweta","Gaurav" ,"Pawan","Ritu","Deepak","Sonal","Kunal","Anushka","Raghav","Simran","Pranav","Neetu" ,"Satyam","Aishwarya","Harsh","Mansi" ]
domains = ["gmail.com", "yahoo.com", "outlook.com", "example.com"]
cities = ["Mumbai", "Delhi", "Pune", "Bangalore", "Chennai", "Hyderabad", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow", "Indore", "Thane", "Nashik", "Visakhapatnam", "Bhopal", "Patna", "Vadodara", "Ghaziabad", "Ludhiana", "Agra"]
states = ["Maharashtra", "Delhi", "Karnataka", "TamilNadu", "Telangana","Odisha","Gujarat","Rajasthan","UttarPradesh","MadhyaPradesh","Bihar","WestBengal","Haryana","Punjab","Chhattisgarh","Jharkhand","Assam","Uttarakhand","HimachalPradesh","Tripura","Meghalaya","Manipur","Nagaland","Goa","ArunachalPradesh","Mizoram","Sikkim","AndhraPradesh","Kerala"]
countries = ["India", "USA", "Canada", "UK", "Australia", "Germany", "France", "Japan", "Singapore", "UAE", "SaudiArabia", "SouthAfrica", "Brazil", "Mexico", "Russia", "Italy", "Spain", "Netherlands", "Sweden", "Switzerland"]
positions = ["SoftwareEngineer", "DataScientist", "BackendDeveloper", "QAEngineer", "DevOpsEngineer", "ProductManager", "UXDesigner", "DataAnalyst", "FullStackDeveloper", "SystemAdministrator", "MobileDeveloper", "CloudArchitect", "AIEngineer", "CybersecurityAnalyst", "DatabaseAdministrator", "NetworkEngineer", "TechnicalLead", "ProjectManager", "BusinessAnalyst", "HRManager"]
skills_pool = ["Python", "Java", "SQL", "FastAPI", "React", "Docker", "AWS", "Kubernetes", "MachineLearning", "DataAnalysis", "Communication", "Leadership", "ProblemSolving", "TimeManagement", "Teamwork", "Adaptability", "CriticalThinking", "Creativity", "ProjectManagement", "CloudComputing", "Cybersecurity", "AgileMethodologies"]
qualifications = ["BTech", "MTech", "BSc", "MSc", "MBA", "PhD", "Diploma", "HighSchool", "AssociateDegree", "ProfessionalCertificate"]
marital_statuses = ["Single", "Married"]
genders = ["Male", "Female","Transgender"]
nationalities = ["Indian", "American", "Canadian", "British"]
companies = ["Infosys", "TCS", "Google", "Amazon", "StartupX"]
buttons = ["submit", "next", "register", "continue"]

# -----------------------------
# RANDOM GENERATORS
# -----------------------------
def rand_name():
    return random.choice(names)

def rand_email(name):
    return f"{name.lower()}{random.randint(1,999)}@{random.choice(domains)}"

def rand_phone():
    return str(random.randint(7000000000, 9999999999))

def rand_age():
    return str(random.randint(18, 50))

def rand_dob():
    start_date = datetime(1975, 1, 1)
    end_date = datetime(2005, 12, 31)
    delta = end_date - start_date
    random_days = random.randint(0, delta.days)
    d = start_date + timedelta(days=random_days)
    return d.strftime("%d-%m-%Y")

def rand_address():
    return f"{random.randint(10,999)}, MG Road"

def rand_pincode():
    return str(random.randint(100000, 999999))

def rand_linkedin(name):
    return f"https://linkedin.com/in/{name.lower()}{random.randint(1,99)}"

def rand_portfolio(name):
    return f"https://{name.lower()}portfolio.com"

def rand_experience():
    return str(random.randint(0, 15))

def rand_income():
    return str(random.randint(200000, 3000000))

def rand_notice():
    return str(random.choice([15, 30, 60, 90]))

def rand_skills():
    return ",".join(random.sample(skills_pool, k=random.randint(2, 5)))

# -----------------------------
# FIELD VALUE DISPATCH
# -----------------------------
def get_value(field, name):
    if field == "name":
        return name
    if field == "email":
        return rand_email(name)
    if field == "phone":
        return rand_phone()
    if field == "age":
        return rand_age()
    if field == "dob":
        return rand_dob()
    if field == "nationality":
        return random.choice(nationalities)
    if field == "marital_status":
        return random.choice(marital_statuses)
    if field == "address":
        return rand_address()
    if field == "city":
        return random.choice(cities)
    if field == "state":
        return random.choice(states)
    if field == "pincode":
        return rand_pincode()
    if field == "country":
        return random.choice(countries)
    if field == "linkedin":
        return rand_linkedin(name)
    if field == "portfolio":
        return rand_portfolio(name)
    if field == "gender":
        return random.choice(genders)
    if field == "position":
        return random.choice(positions)
    if field == "experience_years":
        return rand_experience()
    if field == "annual_income":
        return rand_income()
    if field == "highest_qualification":
        return random.choice(qualifications)
    if field == "notice_period":
        return rand_notice()
    if field == "current_company":
        return random.choice(companies)
    if field == "skills":
        return rand_skills()
    return "NA"

# -----------------------------
# SCENARIO BUILDER
# -----------------------------
def generate_line():
    name = rand_name()
    button = random.choice(buttons)

    # randomly pick 2–5 fields per scenario
    selected_fields = random.sample(fields, k=random.randint(2, 5))

    text_parts = []
    action_parts = []

    for f in selected_fields:
        val = get_value(f, name)

        # TEXT PART
        if f in ["position", "highest_qualification", "skills"]:
            text_parts.append(f"selects {f.replace('_',' ')} {val}")
            action_parts.append(f"ACTION_SELECT FIELD_{f} VALUE_{val}")
        else:
            text_parts.append(f"enters {f.replace('_',' ')} {val}")
            action_parts.append(f"ACTION_INPUT FIELD_{f} VALUE_{val}")

    sentence = "User " + " and ".join(text_parts) + f" and clicks {button}"
    action = " ".join(action_parts) + f" ACTION_CLICK TARGET_{button}"

    return f"{sentence} {action}"

# -----------------------------
# GENERATE DATASET
# -----------------------------
num_samples = 30000
output_path = "/Users/mukeshdas/Desktop/custom_llm/custom_llm/data/raw/scenarios.txt"

with open(output_path, "w") as f:
    for _ in range(num_samples):
        f.write(generate_line() + "\n")

print(f"✅ Generated {num_samples} scenarios at {output_path}")
