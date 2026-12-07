// mute the console
import "src/_test_utilities/consoleMock";

import React from "react";
import { renderToBuffer } from "@react-pdf/renderer";
import SkillReportPDF from "src/experiences/report/reportPdf/SkillReportPDF";
import { defaultSkillsReportOutputConfig } from "src/experiences/report/config/default";
import { Experience } from "src/experiences/experienceService/experiences.types";
import {
  experiencesWithoutSkills,
  longSummariesExperiences,
  PAGE_BREAK_SWEEP_VALUES,
  pageBreakSweepExperiences,
} from "src/experiences/report/reportPdf/_test_utilities/pageBreakExperiences";

// Regression test for CORE-925: the disclaimer footer was drawn over the report content.
//
// The footer is `fixed` and absolutely positioned at the bottom of every page; the page's paddingBottom reserves
// room for it. react-pdf is supposed to move any content that does not fit above that padding to the next page,
// but some layouts defeat its pagination and the content is drawn under the footer instead.
// This test renders the real report with the real fonts, captures the page layout react-pdf computes, and checks
// that no content ends inside the footer area or past the right edge of the page.

// Capture the laid-out document react-pdf produces while rendering.
const mockLayouts: LayoutNode[] = [];
jest.mock("@react-pdf/layout", () => {
  const actual = jest.requireActual("@react-pdf/layout");
  const layout = actual.default ?? actual;
  return {
    __esModule: true,
    ...actual,
    default: async (...args: unknown[]) => {
      const result = await layout(...args);
      mockLayouts.push(result);
      return result;
    },
  };
});

// styles.ts registers the Inter font with a URL path ("/fonts/..."), which only resolves in the browser.
// Point it at the files in public/ so the text is measured with the real font metrics.
jest.mock("@react-pdf/renderer", () => {
  const mockPath = jest.requireActual("path");
  const actual = jest.requireActual("@react-pdf/renderer");
  const register = actual.Font.register.bind(actual.Font);
  actual.Font.register = (options: { family: string; fonts: { src: string }[] }) =>
    register({
      ...options,
      fonts: options.fonts.map((font) => ({
        ...font,
        src: mockPath.join(__dirname, "../../../../public", font.src),
      })),
    });
  return actual;
});

// The images (logos, icons) are fetched over HTTP in the browser; their size comes from the styles, so any image will do.
jest.mock("src/experiences/report/util", () => {
  const actual = jest.requireActual("src/experiences/report/util");
  const ONE_PIXEL_PNG =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
  return { ...actual, getBase64Image: async () => ONE_PIXEL_PNG };
});

interface LayoutNode {
  type: string;
  box?: { top: number; left: number; width: number; height: number };
  style?: { width?: number; height?: number; paddingBottom?: number };
  props?: { fixed?: boolean };
  children?: LayoutNode[];
}

interface Problem {
  page: number;
  node: string;
  bottom: number;
  limit: number;
  right: number;
  pageWidth: number;
}

// Allowance for rounding in the layout engine.
const TOLERANCE_PT = 1;

const describeNode = (node: LayoutNode): string => {
  const text = (node.children ?? [])
    .map((child) => (child as unknown as { value?: string }).value ?? "")
    .join("")
    .trim();
  return text ? `${node.type} "${text.slice(0, 60)}"` : node.type;
};

/** Every non-fixed node that ends inside the footer area, or past the right edge, of its page. */
const findOverflowingNodes = (document: LayoutNode): Problem[] => {
  const problems: Problem[] = [];
  (document.children ?? []).forEach((page, pageIndex) => {
    const pageHeight = page.style?.height ?? 0;
    const pageWidth = page.style?.width ?? 0;
    const limit = pageHeight - (page.style?.paddingBottom ?? 0);

    // Box coordinates are relative to the parent, so accumulate the parent's offset.
    const visit = (node: LayoutNode, parentTop: number, parentLeft: number) => {
      if (node.props?.fixed) return; // the footer and the logos: positioned by react-pdf on every page
      if (!node.box) return; // text runs inside a Text node have no box of their own
      const top = parentTop + node.box.top;
      const left = parentLeft + node.box.left;
      const bottom = top + node.box.height;
      const right = left + node.box.width;
      // Empty nodes (e.g. an empty skills list) take no space, so they cannot overlap anything.
      if (node.box.height > 0 && (bottom > limit + TOLERANCE_PT || right > pageWidth + TOLERANCE_PT)) {
        problems.push({ page: pageIndex + 1, node: describeNode(node), bottom, limit, right, pageWidth });
      }
      (node.children ?? []).forEach((child) => visit(child, top, left));
    };
    (page.children ?? []).forEach((child) => visit(child, 0, 0));
  });
  return problems;
};

const layOutReport = async (experiences: Experience[]): Promise<LayoutNode> => {
  mockLayouts.length = 0;
  await renderToBuffer(
    <SkillReportPDF
      name=""
      email="someone@example.org"
      phone=""
      address="Jomvu, Mombasa"
      experiences={experiences}
      conversationConductedAt="2026-06-04T00:00:00Z"
      config={defaultSkillsReportOutputConfig}
    />
  );
  // react-pdf lays the document out once per render
  expect(mockLayouts).toHaveLength(1);
  return mockLayouts[0];
};

describe("SkillReportPDF page layout", () => {
  beforeAll(() => {
    process.env.PUBLIC_URL = "";
  });

  test.each([
    ["long summaries (CORE-925 attachment G1)", longSummariesExperiences()],
    ["experiences without skills (CORE-925 attachment G2)", experiencesWithoutSkills()],
    ...PAGE_BREAK_SWEEP_VALUES.map(
      (extraSentences) =>
        [`page breaks shifted by ${extraSentences} summary sentences`, pageBreakSweepExperiences(extraSentences)] as [
          string,
          Experience[],
        ]
    ),
  ])(
    "should not draw any content under the footer or past the page edge: %s",
    async (_description, givenExperiences) => {
      // GIVEN experiences that make the report break across pages at awkward places

      // WHEN the report is laid out
      const actualDocument = await layOutReport(givenExperiences);

      // THEN the report has more than one page (so the case does exercise page breaking)
      expect((actualDocument.children ?? []).length).toBeGreaterThan(1);
      // AND no content ends inside the footer area or past the right edge of its page
      expect(findOverflowingNodes(actualDocument)).toEqual([]);
    },
    60000
  );
});
