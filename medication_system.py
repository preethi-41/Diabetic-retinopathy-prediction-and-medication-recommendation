class MedicationRecommendationSystem:
    def __init__(self):
        self.severity_levels = {
            0: "No Diabetic Retinopathy",
            1: "Mild Non-Proliferative DR",
            2: "Moderate Non-Proliferative DR", 
            3: "Severe Non-Proliferative DR",
            4: "Proliferative DR"
        }
        
        self.recommendations = {
            0: {
                "condition": "No Diabetic Retinopathy",
                "urgency": "Low",
                "next_checkup": "Annual eye examination",
                "medications": [
                    "Continue current diabetes management",
                    "Maintain optimal blood sugar control",
                    "Blood pressure control if needed",
                    "Cholesterol management"
                ],
                "lifestyle": [
                    "Regular exercise",
                    "Healthy diet",
                    "Quit smoking",
                    "Maintain healthy weight"
                ],
                "monitoring": [
                    "Regular blood glucose monitoring",
                    "HbA1c every 3-6 months",
                    "Annual comprehensive eye exam"
                ]
            },
            1: {
                "condition": "Mild Non-Proliferative DR",
                "urgency": "Low to Moderate", 
                "next_checkup": "6-12 months",
                "medications": [
                    "Intensify blood sugar control",
                    "ACE inhibitors or ARBs for blood pressure",
                    "Statins for cholesterol management",
                    "Consider anti-VEGF if macular edema present"
                ],
                "lifestyle": [
                    "Strict diabetes control",
                    "Low-sodium diet",
                    "Regular physical activity",
                    "Weight management"
                ],
                "monitoring": [
                    "Eye examination every 6-12 months",
                    "Monthly blood glucose monitoring",
                    "Quarterly HbA1c",
                    "Regular blood pressure checks"
                ]
            },
            2: {
                "condition": "Moderate Non-Proliferative DR",
                "urgency": "Moderate",
                "next_checkup": "3-6 months",
                "medications": [
                    "Intensive blood sugar management",
                    "ACE inhibitors/ARBs mandatory",
                    "High-dose statins",
                    "Anti-VEGF injections for macular edema",
                    "Consider laser photocoagulation"
                ],
                "lifestyle": [
                    "Very strict diabetes control",
                    "Dietitian consultation",
                    "Supervised exercise program",
                    "Comprehensive cardiac risk reduction"
                ],
                "monitoring": [
                    "Eye exam every 3-6 months",
                    "Bi-monthly glucose monitoring",
                    "Bi-monthly HbA1c",
                    "Monthly blood pressure monitoring",
                    "Lipid panel every 3 months"
                ]
            },
            3: {
                "condition": "Severe Non-Proliferative DR",
                "urgency": "High",
                "next_checkup": "1-3 months",
                "medications": [
                    "Immediate intensive glycemic control",
                    "Multiple anti-hypertensive agents",
                    "High-intensity statin therapy",
                    "Anti-VEGF therapy (multiple injections)",
                    "Urgent laser photocoagulation",
                    "Consider corticosteroids"
                ],
                "lifestyle": [
                    "Endocrinologist consultation mandatory",
                    "Comprehensive lifestyle modification",
                    "Cardiac rehabilitation program",
                    "Nutritional counseling"
                ],
                "monitoring": [
                    "Monthly eye examinations",
                    "Weekly glucose monitoring",
                    "Monthly HbA1c",
                    "Weekly blood pressure checks",
                    "Monthly lipid monitoring",
                    "Kidney function tests"
                ]
            },
            4: {
                "condition": "Proliferative DR",
                "urgency": "Emergency",
                "next_checkup": "2-4 weeks",
                "medications": [
                    "Emergency anti-VEGF therapy",
                    "Immediate pan-retinal laser photocoagulation",
                    "Vitrectomy if vitreous hemorrhage",
                    "Multiple anti-hypertensive medications",
                    "Insulin therapy mandatory",
                    "Possible corticosteroid implants"
                ],
                "lifestyle": [
                    "Immediate medical supervision",
                    "Hospitalization may be required",
                    "Complete lifestyle overhaul",
                    "Multi-specialty care coordination"
                ],
                "monitoring": [
                    "Bi-weekly or weekly eye exams",
                    "Daily glucose monitoring",
                    "Bi-weekly HbA1c",
                    "Daily blood pressure monitoring",
                    "Weekly comprehensive metabolic panel",
                    "Continuous medical supervision"
                ]
            }
        }
    
    def get_recommendation(self, severity_level):
        """Get medication and treatment recommendations based on severity"""
        if severity_level not in self.recommendations:
            return None
        
        return self.recommendations[severity_level]
    
    def format_recommendation(self, severity_level, confidence_score=None):
        """Format recommendation for display"""
        rec = self.get_recommendation(severity_level)
        if not rec:
            return "Invalid severity level"
        
        output = f"""

Severity Level: {severity_level} - {rec['condition']}
Urgency: {rec['urgency']}
Next Eye Examination: {rec['next_checkup']}
{f'Confidence Score: {confidence_score:.2%}' if confidence_score else ''}

RECOMMENDED MEDICATIONS:
"""
        for i, med in enumerate(rec['medications'], 1):
            output += f"  {i}. {med}\n"
        
        output += "\nLIFESTYLE MODIFICATIONS:\n"
        for i, lifestyle in enumerate(rec['lifestyle'], 1):
            output += f"  {i}. {lifestyle}\n"
        
        output += "\nMONITORING REQUIREMENTS:\n"
        for i, monitor in enumerate(rec['monitoring'], 1):
            output += f"  {i}. {monitor}\n"
        
        output += """
========================================
IMPORTANT: This is a recommendation system only. 
Please consult with your ophthalmologist and healthcare provider 
for personalized medical advice and treatment.
========================================
"""
        return output
    
    def get_emergency_referral(self, severity_level):
        """Determine if emergency referral is needed"""
        if severity_level >= 3:
            return True, "IMMEDIATE OPHTHALMOLOGY REFERRAL REQUIRED"
        elif severity_level == 2:
            return True, "URGENT OPHTHALMOLOGY REFERRAL RECOMMENDED"
        else:
            return False, "Routine ophthalmology follow-up"
