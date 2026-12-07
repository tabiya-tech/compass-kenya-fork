import { DiveInPhase, Experience, Skill, WorkType } from "src/experiences/experienceService/experiences.types";

// Experiences that make the Skills Report PDF break across pages at awkward places.
// Shared by the page-layout regression test and the Storybook stories, so the cases a reviewer can look at
// are the same cases the test checks.
// Modelled on the reports attached to CORE-925, where the footer disclaimer was drawn over the content.

const LONG_SUMMARY =
  "Experienced Household Cook with a strong foundation in preparing breakfast, lunch, and dinner, alongside " +
  "maintaining kitchen cleanliness. Dedicated to self-study in Swahili cuisine and baking, with a proactive approach " +
  "to learning new culinary techniques. Eager to pursue formal education to further develop and advance culinary " +
  "talents, including pastry and baking skills. Also provided health and self-care advice to peers.";

const SENTENCE = "Handled daily sales and kept records of stock for the shop owner. ";

const makeSkill = (preferredLabel: string, index: number): Skill => ({
  UUID: `skill-${index}-${preferredLabel}`,
  preferredLabel,
  description: `${preferredLabel}: a description that is long enough to take two lines in the skills description section of the report.`,
  altLabels: [],
  orderIndex: index,
});

const makeExperience = (uuid: string, overrides: Partial<Experience>, skillLabels: string[]): Experience => ({
  UUID: uuid,
  timeline: { start: "2023", end: "Present" },
  experience_title: "Experience title",
  company: "Company",
  location: "Mombasa",
  work_type: WorkType.FORMAL_SECTOR_WAGED_EMPLOYMENT,
  top_skills: skillLabels.map(makeSkill),
  remaining_skills: [],
  summary: null,
  exploration_phase: DiveInPhase.PROCESSED,
  ...overrides,
});

/** Like CORE-925 attachment G1: long summaries, so the second category starts near the bottom of page 1. */
export const longSummariesExperiences = (): Experience[] => [
  makeExperience(
    "g1-shop",
    { experience_title: "Selling milk in a shop", company: "Shop", location: "Miritini estate", summary: LONG_SUMMARY },
    [
      "food storage",
      "accept own accountability",
      "comply with food safety and hygiene",
      "maintain relationship with customers",
      "assist customers",
      "operate cash register",
      "apply numeracy skills",
      "handle financial transactions",
      "product comprehension",
      "characteristics of services",
    ]
  ),
  makeExperience(
    "g1-cook",
    { work_type: WorkType.UNSEEN_UNPAID, experience_title: "Household cook", company: "Home", summary: LONG_SUMMARY },
    [
      "food materials",
      "wash the dishes",
      "bake confections",
      "prepare desserts",
      "buy groceries",
      "encourage social service users to preserve their independence in their daily activities",
      "advise on healthy lifestyles",
      "support social service users to live at home",
    ]
  ),
];

/** Like CORE-925 attachment G2: experiences without summary or skills, so an experience header lands on the page edge. */
export const experiencesWithoutSkills = (): Experience[] => [
  makeExperience(
    "g2-retail",
    { work_type: WorkType.SELF_EMPLOYMENT, experience_title: "Selling ladies items", summary: LONG_SUMMARY },
    [
      "sell clothing items to customers",
      "place orders for clothing merchandise",
      "work independently in sales",
      "fruit and vegetable products",
      "style hair",
      "advise on hair style",
      "promote ideas, products, services",
      "demonstrate products' features",
      "apply social media marketing",
      "use internet to increase sales",
    ]
  ),
  makeExperience(
    "g2-health",
    { experience_title: "Community Health Officer", company: "Kenya Medical Training college", summary: null },
    []
  ),
  makeExperience("g2-program", { work_type: null, experience_title: "Engaging in a youth program", summary: null }, []),
];

/**
 * Both attachment cases after a first experience whose summary has `extraSentences` more sentences.
 * Increasing `extraSentences` moves every later page break down a little, so a range of values makes the
 * breaks land on headings, summaries and skill lists in turn.
 */
export const pageBreakSweepExperiences = (extraSentences: number): Experience[] => [
  makeExperience(
    `sweep-${extraSentences}`,
    { experience_title: "First job", summary: SENTENCE.repeat(1 + extraSentences) },
    ["a skill", "another skill", "third skill"]
  ),
  ...experiencesWithoutSkills(),
  ...longSummariesExperiences(),
];

/** The `extraSentences` values the regression test checks. Every second sentence moves the breaks by one line. */
export const PAGE_BREAK_SWEEP_VALUES = Array.from({ length: 13 }, (_, i) => i * 2);
