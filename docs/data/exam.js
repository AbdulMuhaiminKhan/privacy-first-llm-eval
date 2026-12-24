export default {
 "pages": [
  "Quillfeather Robotics - Employee Operations Handbook 2026\n(Fictional company. Created as an evaluation corpus for offline question answering.)\n\nSection 1: About the Company and Onboarding\n\nQuillfeather Robotics was founded in 2017 in Leipzig, Germany, by Mirela Hofstad and Tobias Veen. The company designs warehouse picking robots and the fleet software that coordinates them. The headquarters remains in Leipzig, and a second engineering office opened in Porto, Portugal, in 2022. As of January 2026 the company employs 412 people across both sites.\n\nEvery new hire joins the onboarding programme called Launchpad. Launchpad lasts 21 calendar days and ends with a short demo where the new hire presents one improvement they would make to an internal tool. Each new hire is assigned an onboarding buddy who always comes from a different team, so that newcomers build connections outside their own department.\n\nLaptops are issued on the first day. Every laptop must be enrolled in the company device-management system within 48 hours of being issued; unenrolled devices lose access to internal systems automatically. New hires receive their building access badge from the reception desk on day one and must return it on their last working day.",
  "Section 2: Working Hours, Leave and Remote Work\n\nQuillfeather uses flexible working time with core hours from 10:00 to 15:00 CET, during which employees are expected to be reachable. Outside core hours, employees plan their own schedule with their team.\n\nFull-time employees receive 28 days of annual leave per calendar year plus 2 additional Focus Days, which are meant for uninterrupted deep work or learning and cannot be combined with public holidays. Up to 5 unused annual-leave days may be carried over into the next year; carried-over days must be used by 31 March or they expire.\n\nIn case of illness, employees must notify their manager before 09:30 on the first day of absence. A doctor's certificate is required from the 4th consecutive day of sickness.\n\nEmployees may work remotely up to 3 days per week. In addition, each employee may use up to 20 Work-From-Anywhere days per year, which allow working from another country for short periods, subject to a tax check by the People team. Parents receive a company top-up of parental-leave pay to 80 percent of their salary for up to 14 weeks.",
  "Section 3: Expenses and Travel\n\nAll business expenses must be submitted through the Ledgerline expense tool within 30 days of the purchase. An itemised receipt is required for every expense above 25 euros; smaller expenses may be submitted with a short written description instead.\n\nThe standard hotel limit is 160 euros per night. For London, Paris and Zurich the limit is raised to 220 euros per night because of higher local prices. Train travel is the preferred mode for any trip that takes less than 5 hours by rail. Flights shorter than 6 hours are booked in economy class; flights of 6 hours or longer may be booked in premium economy.\n\nThe daily meal allowance (per diem) for domestic trips within Germany is 42 euros. International per diems follow the official government rates for the destination country.\n\nAny single trip or purchase with an expected total cost above 2,000 euros requires written approval from a director before booking. Corporate credit cards are issued only to employees who travel more than 6 times per year.",
  "Section 4: IT Security\n\nAll passwords must be at least 14 characters long and must be stored in the company password manager, KeyHarbor. Multi-factor authentication is mandatory for every account. Engineering staff must use hardware security keys as their second factor; other staff may use an authenticator app.\n\nSuspected phishing emails must be reported using the Report Phish button in the mail client, which forwards the message to the security team. A lost or stolen device must be reported to the Security Desk within 1 hour of noticing the loss, by calling internal extension 4400.\n\nSecurity awareness training is mandatory every 6 months, and the security team runs a phishing simulation once per quarter.\n\nCompany data is classified into four levels: Public, Internal, Confidential and Restricted. Restricted data, such as customer warehouse layouts and source code for safety controllers, must never be stored on personal devices and may only be shared through the approved encrypted file-transfer service, Parcelvault.",
  "Section 5: Engineering Practices\n\nChanges to the main branch of firmware repositories require at least 2 approving code reviews. All other repositories require at least 1 approving review. New services must reach a minimum of 80 percent automated test coverage before their first production release.\n\nProduction deployments are frozen on Fridays after 14:00 and during the last two weeks of December. Emergency fixes during a freeze require approval from the on-call incident commander.\n\nIncidents are classified from SEV1 (most severe) to SEV4. For a SEV1 incident, the on-call engineer must respond within 15 minutes. A written postmortem is required for every SEV1 and SEV2 incident and must be published within 5 business days of the incident being resolved.\n\nThe on-call rotation lasts one week, and the handoff between engineers takes place every Monday at 11:00. Engineers on call receive an on-call allowance of 300 euros per week.",
  "Section 6: Learning and Benefits\n\nEach employee has an annual learning budget of 1,500 euros for courses, books and conferences. Conference attendance must be approved by the employee's manager at least 6 weeks in advance. German and Portuguese language courses are covered at 100 percent and do not count against the learning budget.\n\nQuillfeather offers bicycle leasing through the PedalPlan programme. For the company pension scheme, Quillfeather matches employee contributions up to 4 percent of gross salary.\n\nWork laptops are refreshed every 3 years, or earlier if a device fails and cannot be repaired.\n\nThe internal hackathon, Featherfest, takes place twice a year, in May and November. Winning teams receive an extra Focus Day and their project is considered for the product roadmap."
 ],
 "questions": [
  {
   "id": "q15",
   "question": "An employee has a 7-hour flight. Which cabin class may they book?",
   "answer": "Premium economy",
   "answerable": true,
   "keywords": [
    "premium"
   ]
  },
  {
   "id": "q07",
   "question": "How many days off does a full-time employee get per year in total, counting annual leave and Focus Days?",
   "answer": "30 days (28 annual leave + 2 Focus Days)",
   "answerable": true,
   "keywords": [
    "30|thirty"
   ]
  },
  {
   "id": "q23",
   "question": "Through which service may Restricted data be shared?",
   "answer": "Parcelvault",
   "answerable": true,
   "keywords": [
    "Parcelvault"
   ]
  },
  {
   "id": "q58",
   "question": "What is the dress code at the Leipzig office?",
   "answer": "Not in the document",
   "answerable": false,
   "keywords": []
  },
  {
   "id": "q25",
   "question": "When are production deployments frozen?",
   "answer": "Fridays after 14:00 and the last two weeks of December",
   "answerable": true,
   "keywords": [
    "friday|fridays",
    "december"
   ]
  },
  {
   "id": "q14",
   "question": "What is the maximum hotel rate per night for a business trip to Hamburg?",
   "answer": "160 euros (standard limit)",
   "answerable": true,
   "keywords": [
    "160"
   ]
  },
  {
   "id": "q20",
   "question": "Which extension should be called to report a lost laptop, and how quickly?",
   "answer": "Extension 4400, within 1 hour",
   "answerable": true,
   "keywords": [
    "4400",
    "1 hour|one hour|60 minutes"
   ]
  },
  {
   "id": "q59",
   "question": "How many employees work in the Porto office?",
   "answer": "Not in the document",
   "answerable": false,
   "keywords": []
  },
  {
   "id": "q27",
   "question": "Is a written postmortem required for a SEV3 incident?",
   "answer": "No, postmortems are only required for SEV1 and SEV2",
   "answerable": true,
   "keywords": [
    "no|not"
   ]
  },
  {
   "id": "q35",
   "question": "What does the company build?",
   "answer": "Warehouse picking robots and the fleet software that coordinates them",
   "answerable": true,
   "keywords": [
    "warehouse",
    "robot|robots"
   ]
  }
 ]
};
