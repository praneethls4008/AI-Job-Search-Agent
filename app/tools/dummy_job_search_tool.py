from langchain_core.tools import tool

JOB_DATA = [

    {
        "title": "SDET Engineer",
        "company": "Company A",
        "location": "Hyderabad",
        "experience": "3-5 years",
        "skills": [
            "Java",
            "Selenium",
            "Playwright"
        ],
        "work_mode": "Hybrid"
    },

    {
        "title": "Automation Engineer",
        "company": "Company B",
        "location": "India",
        "experience": "3-5 years",
        "skills": [
            "Playwright",
            "TypeScript",
            "Python"
        ],
        "work_mode": "Remote"
    },

    {
        "title": "QA Engineer",
        "company": "Company C",
        "location": "Bangalore",
        "experience": "2-4 years",
        "skills": [
            "Selenium",
            "Java",
            "API Testing"
        ],
        "work_mode": "Hybrid"
    }

]

@tool
def search_jobs(
    role: str,
    location: str,
    required_skill: str = ""
) -> list[dict]:
    """
    Search available job listings by role,
    location and required skill.
    """

    results = []

    for job in JOB_DATA:

        if role.lower() not in job["title"].lower():
            continue

        if (
            location.lower() not in job["location"].lower()
            and location.lower() != "india"
        ):
            continue

        if required_skill:

            if required_skill.lower() not in [
                skill.lower()
                for skill in job["skills"]
            ]:
                continue

        results.append(job)

    return results


