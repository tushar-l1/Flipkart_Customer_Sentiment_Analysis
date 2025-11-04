"""
Sample Customer Support Tickets for Sentiment Analysis
Realistic customer complaints across different categories and sentiment levels
"""

SAMPLE_TICKETS = [
    {
        "id": "TICKET_001",
        "timestamp": "2024-01-15 09:30:00",
        "channel": "email",
        "subject": "Login Issues - URGENT",
        "text": """
        I am extremely frustrated! I've been trying to log into my account for the past 2 hours and it keeps saying 'invalid credentials' even though I'm using the correct password. I have an important presentation today and I NEED access to my files immediately. This is completely unacceptable! I've been a customer for 3 years and never had such terrible service. Please fix this RIGHT NOW or I'm switching to your competitor!
        """,
        "customer_id": "CUST_12345",
        "expected_category": "account_issues",
        "expected_sentiment": "negative"
    },
    
    {
        "id": "TICKET_002", 
        "timestamp": "2024-01-15 10:15:00",
        "channel": "chat",
        "subject": "Billing Question",
        "text": """
        Hi there! I noticed I was charged $29.99 yesterday but I can't remember what this charge is for. Could you please help me understand what this payment was for? I checked my subscription and it shows $19.99/month, so I'm a bit confused about the extra $10. Thanks for your help!
        """,
        "customer_id": "CUST_67890",
        "expected_category": "billing_issues",
        "expected_sentiment": "neutral"
    },
    
    {
        "id": "TICKET_003",
        "timestamp": "2024-01-15 11:45:00", 
        "channel": "social_media",
        "subject": "App Keeps Crashing",
        "text": """
        Your mobile app is absolutely terrible! It crashes every single time I try to upload a photo. I've tried restarting my phone, reinstalling the app, clearing cache - NOTHING WORKS! This has been going on for a week now and I'm losing important memories because I can't backup my photos. Fix your buggy software or I'm done with this service forever!
        """,
        "customer_id": "CUST_11111",
        "expected_category": "technical_issues", 
        "expected_sentiment": "negative"
    },
    
    {
        "id": "TICKET_004",
        "timestamp": "2024-01-15 14:20:00",
        "channel": "email",
        "subject": "Thank you for excellent support",
        "text": """
        I just wanted to reach out and thank your support team, especially Sarah, for the amazing help I received yesterday. She was patient, knowledgeable, and solved my problem quickly. The new feature you added last month is exactly what I needed for my business. Keep up the great work! You have a customer for life.
        """,
        "customer_id": "CUST_22222",
        "expected_category": "service_issues",
        "expected_sentiment": "positive"
    },
    
    {
        "id": "TICKET_005",
        "timestamp": "2024-01-15 15:30:00",
        "channel": "phone",
        "subject": "Refund Request - Double Charged",
        "text": """
        I was charged twice for my monthly subscription - once on January 1st for $19.99 and again on January 3rd for the same amount. I only have one active subscription so this is clearly an error. I need the duplicate charge of $19.99 refunded to my credit card immediately. This is causing issues with my bank account. Please resolve this ASAP.
        """,
        "customer_id": "CUST_33333", 
        "expected_category": "billing_issues",
        "expected_sentiment": "negative"
    },
    
    {
        "id": "TICKET_006",
        "timestamp": "2024-01-15 16:45:00",
        "channel": "email",
        "subject": "Feature Request",
        "text": """
        Hello! I've been using your service for about 6 months now and overall I'm quite happy with it. I was wondering if you could add a dark mode feature to the web interface? I work late hours and the bright white background strains my eyes. I know this isn't urgent, but it would really improve my user experience. Thanks for considering this!
        """,
        "customer_id": "CUST_44444",
        "expected_category": "product_issues", 
        "expected_sentiment": "neutral"
    },
    
    {
        "id": "TICKET_007",
        "timestamp": "2024-01-16 08:15:00",
        "channel": "chat",
        "subject": "Server Down - Critical Issue",
        "text": """
        EMERGENCY! Your servers appear to be down and our entire team cannot access the platform. We have a client presentation in 1 hour and all our work is stored on your system. This is costing us money and reputation! We need this fixed immediately or we'll have to consider legal action for business losses. Status page shows everything is fine but clearly it's not!
        """,
        "customer_id": "CUST_55555",
        "expected_category": "technical_issues",
        "expected_sentiment": "negative"
    },
    
    {
        "id": "TICKET_008",
        "timestamp": "2024-01-16 09:30:00",
        "channel": "email", 
        "subject": "Password Reset Help",
        "text": """
        Hi, I forgot my password and I'm trying to reset it, but I'm not receiving the reset email. I've checked my spam folder and it's not there either. Could you please help me reset my password or send the email to a different address? My alternate email is john.doe.backup@email.com. Thank you for your assistance.
        """,
        "customer_id": "CUST_66666",
        "expected_category": "account_issues",
        "expected_sentiment": "neutral"
    },
    
    {
        "id": "TICKET_009",
        "timestamp": "2024-01-16 12:00:00",
        "channel": "social_media",
        "subject": "Slow Customer Service Response",
        "text": """
        I submitted a support ticket 3 days ago and still haven't received any response. This is ridiculous! I'm paying for premium support and getting worse service than free users. Your chat support is always 'busy' and phone support has a 2-hour wait time. How is this acceptable? I'm seriously considering canceling my subscription if this doesn't improve.
        """,
        "customer_id": "CUST_77777",
        "expected_category": "service_issues",
        "expected_sentiment": "negative"
    },
    
    {
        "id": "TICKET_010",
        "timestamp": "2024-01-16 14:45:00",
        "channel": "email",
        "subject": "Package Delivery Issue",
        "text": """
        I ordered a premium package last week (Order #12345) and the tracking shows it was delivered yesterday, but I never received it. I was home all day and no delivery truck came to my address. The tracking says it was left at the front door, but there's nothing there. Can you please investigate with the shipping company and either locate my package or send a replacement? I need this for a project due next week.
        """,
        "customer_id": "CUST_88888",
        "expected_category": "delivery_issues",
        "expected_sentiment": "negative"
    },
    
    {
        "id": "TICKET_011",
        "timestamp": "2024-01-16 16:20:00",
        "channel": "chat",
        "subject": "Love the New Update!",
        "text": """
        Just wanted to say the new update is fantastic! The interface is so much cleaner and the new collaboration features are exactly what our team needed. The performance improvements are noticeable too - everything loads much faster now. Great job to your development team! Looking forward to future updates.
        """,
        "customer_id": "CUST_99999",
        "expected_category": "product_issues",
        "expected_sentiment": "positive"
    },
    
    {
        "id": "TICKET_012",
        "timestamp": "2024-01-17 10:30:00",
        "channel": "email",
        "subject": "Account Suspended Without Warning",
        "text": """
        I woke up this morning to find my account has been suspended with no explanation or warning. I haven't violated any terms of service and I'm current on all payments. This is affecting my business operations and I need my account restored immediately. I've been a loyal customer for 2 years and this treatment is completely unacceptable. I demand an immediate explanation and resolution!
        """,
        "customer_id": "CUST_10101",
        "expected_category": "account_issues", 
        "expected_sentiment": "negative"
    },
    
    {
        "id": "TICKET_013",
        "timestamp": "2024-01-17 13:15:00",
        "channel": "phone",
        "subject": "Missing Features After Update",
        "text": """
        After the latest update, I can't find several features that I use daily. The export function seems to be gone, and the advanced search options are missing. I rely on these features for my work and now I can't complete my tasks efficiently. Please tell me these features weren't permanently removed and how I can access them again.
        """,
        "customer_id": "CUST_12121",
        "expected_category": "product_issues",
        "expected_sentiment": "negative"
    },
    
    {
        "id": "TICKET_014",
        "timestamp": "2024-01-17 15:45:00",
        "channel": "email",
        "subject": "Subscription Cancellation Request",
        "text": """
        I would like to cancel my subscription effective immediately. I'm not satisfied with the recent changes to the service and the price increase wasn't justified by the value provided. Please process my cancellation and confirm that I won't be charged for next month. Also, please let me know how long I'll retain access to my data so I can download everything I need.
        """,
        "customer_id": "CUST_13131",
        "expected_category": "billing_issues",
        "expected_sentiment": "negative"
    },
    
    {
        "id": "TICKET_015",
        "timestamp": "2024-01-17 17:00:00",
        "channel": "chat",
        "subject": "Quick Question About Features",
        "text": """
        Hi! I'm new to your platform and I'm wondering if there's a way to integrate with Google Calendar? I couldn't find this option in the settings but I saw it mentioned in your marketing materials. If this feature exists, could you point me to the right place to set it up? Thanks!
        """,
        "customer_id": "CUST_14141",
        "expected_category": "product_issues",
        "expected_sentiment": "neutral"
    }
]

# Additional metadata for analysis
TICKET_METADATA = {
    "total_tickets": len(SAMPLE_TICKETS),
    "channels": ["email", "chat", "social_media", "phone"],
    "categories": [
        "technical_issues", "billing_issues", "account_issues", 
        "service_issues", "product_issues", "delivery_issues"
    ],
    "sentiment_distribution": {
        "positive": 2,
        "neutral": 4, 
        "negative": 9
    },
    "urgency_keywords": [
        "urgent", "emergency", "critical", "asap", "immediately", 
        "right now", "fix this now"
    ]
}