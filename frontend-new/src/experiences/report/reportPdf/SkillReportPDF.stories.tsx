import { Meta, StoryObj } from "@storybook/react";
import { usePDF } from "@react-pdf/renderer";
import { useEffect, useMemo } from "react";
import SkillReportPDF from "./SkillReportPDF";
import { Experience } from "src/experiences/experienceService/experiences.types";
import {
  experiencesWithoutSkills,
  longSummariesExperiences,
  pageBreakSweepExperiences,
} from "./_test_utilities/pageBreakExperiences";
import { generateRandomExperiences } from "src/experiences/experienceService/_test_utilities/mockExperiencesResponses";
import PrimaryButton from "src/theme/PrimaryButton/PrimaryButton";
import { PDFReportDownloadProvider } from "./provider";
import { defaultSkillsReportOutputConfig } from "../config/default";

const meta: Meta = {
  title: "Report/ReportPdf",
  tags: ["autodocs"],
  argTypes: {},
};

export default meta;

const mockedData = {
  name: "John Doe",
  email: "john.doe@example.com",
  phone: "123-456-7890",
  address: "123 Main St, Chicago, USA",
  experiences: generateRandomExperiences(2),
  conversationConductedAt: "2021-08-01T00:00:00Z",
};

const reportDownloadProvider = new PDFReportDownloadProvider(defaultSkillsReportOutputConfig);

export const Shown = () => (
  <PrimaryButton onClick={() => reportDownloadProvider.download(mockedData)}>Download Report Pdf</PrimaryButton>
);

export const ShownWithSingleExperience = () => {
  return (
    <PrimaryButton
      onClick={() =>
        reportDownloadProvider.download({
          ...mockedData,
          experiences: generateRandomExperiences(1).slice(0, 1),
        })
      }
    >
      Download Report Pdf
    </PrimaryButton>
  );
};

export const ShownWithManyExperiences = () => {
  return (
    <PrimaryButton
      onClick={() =>
        reportDownloadProvider.download({
          ...mockedData,
          experiences: generateRandomExperiences(10),
        })
      }
    >
      Download Report Pdf
    </PrimaryButton>
  );
};

export const ShownWithUncategorizedExperiences = () => {
  return (
    <PrimaryButton
      onClick={() =>
        reportDownloadProvider.download({
          ...mockedData,
          experiences: generateRandomExperiences(2).map((experience) => ({
            ...experience,
            work_type: null,
          })),
        })
      }
    >
      Download Report Pdf
    </PrimaryButton>
  );
};

export const ShownWithNoPersonalInfo = () => {
  return (
    <PrimaryButton
      onClick={() =>
        reportDownloadProvider.download({
          ...mockedData,
          name: "",
          email: "",
          phone: "",
          address: "",
        })
      }
    >
      Download Report Pdf
    </PrimaryButton>
  );
};

export const ShownWithSomePersonalInfo = () => {
  return (
    <PrimaryButton
      onClick={() =>
        reportDownloadProvider.download({
          ...mockedData,
          email: "",
          phone: "",
        })
      }
    >
      Download Report Pdf
    </PrimaryButton>
  );
};

export const ShownWithNoCompany = () => {
  return (
    <PrimaryButton
      onClick={() =>
        reportDownloadProvider.download({
          ...mockedData,
          experiences: [
            {
              ...generateRandomExperiences(1)[0],
              company: "",
            },
          ],
        })
      }
    >
      Download Report Pdf
    </PrimaryButton>
  );
};

export const ShownWithNoLocation = () => {
  return (
    <PrimaryButton
      onClick={() =>
        reportDownloadProvider.download({
          ...mockedData,
          experiences: [
            {
              ...generateRandomExperiences(1)[0],
              location: "",
            },
          ],
        })
      }
    >
      Download Report Pdf
    </PrimaryButton>
  );
};

export const ShownWithNoSummary = () => {
  return (
    <PrimaryButton
      onClick={() =>
        reportDownloadProvider.download({
          ...mockedData,
          experiences: [
            {
              ...generateRandomExperiences(1)[0],
              summary: "",
            },
          ],
        })
      }
    >
      Download Report Pdf
    </PrimaryButton>
  );
};

// Page-break stories (CORE-925).
// They show the report inline, so the page breaks can be checked by eye: on every page, the disclaimer box at the
// bottom must not cover any content, and headings must not be left alone at the bottom of a page.
// SkillReportPDF.pageLayout.test.tsx checks the same cases automatically.

const PageBreakPreview = ({ experiences }: { experiences: Experience[] }) => {
  // Memoised so that the hook's own state updates do not create a new document and render the PDF again.
  const report = useMemo(
    () => (
      <SkillReportPDF
        name=""
        email={mockedData.email}
        phone=""
        address="Jomvu, Mombasa"
        experiences={experiences}
        conversationConductedAt={mockedData.conversationConductedAt}
        config={defaultSkillsReportOutputConfig}
      />
    ),
    [experiences]
  );
  const [pdf, updatePdf] = usePDF({ document: report });
  useEffect(() => updatePdf(report), [report, updatePdf]);

  if (pdf.error) return <p>Failed to render the report: {pdf.error}</p>;
  // Our own iframe rather than react-pdf's PDFViewer: PDFViewer's types do not allow a title, and an iframe needs
  // one for screen readers (axe rule "frame-title", checked by the accessibility tests).
  return (
    <iframe
      title="Skills report preview"
      src={pdf.url ? `${pdf.url}#toolbar=1` : undefined}
      width="100%"
      height={1100}
    />
  );
};

/** Like CORE-925 attachment G1: long summaries; the second category starts near the bottom of page 1. */
export const PageBreakWithLongSummaries = () => <PageBreakPreview experiences={longSummariesExperiences()} />;

/** Like CORE-925 attachment G2: experiences without summary or skills; an experience header lands on the page edge. */
export const PageBreakWithExperiencesWithoutSkills = () => (
  <PageBreakPreview experiences={experiencesWithoutSkills()} />
);

/** Move the "extra sentences" slider to shift every page break down, one line at a time. */
export const PageBreakSweep: StoryObj<{ extraSentences: number }> = {
  args: { extraSentences: 0 },
  argTypes: { extraSentences: { control: { type: "range", min: 0, max: 30, step: 1 } } },
  render: ({ extraSentences }) => <PageBreakPreview experiences={pageBreakSweepExperiences(extraSentences)} />,
};
