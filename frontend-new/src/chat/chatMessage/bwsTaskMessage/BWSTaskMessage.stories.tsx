import type { Meta, StoryObj } from "@storybook/react";
import { action } from "@storybook/addon-actions";
import BWSTaskMessage from "./BWSTaskMessage";
import { BWSAlternative } from "./BWSTaskMessage.types";

const fiveAlternatives: BWSAlternative[] = [
  { wa_id: "wa-1", label: "Working with numbers and data" },
  { wa_id: "wa-2", label: "Leading and encouraging others" },
  { wa_id: "wa-3", label: "Repairing and maintaining equipment" },
  { wa_id: "wa-4", label: "Caring for people" },
  { wa_id: "wa-5", label: "Selling products and services" },
];

const meta: Meta<typeof BWSTaskMessage> = {
  title: "Chat/ChatMessage/BWSTaskMessage",
  component: BWSTaskMessage,
  tags: ["autodocs"],
  args: {
    taskId: "task-1",
    taskNumber: 1,
    totalTasks: 12,
    alternatives: fiveAlternatives,
    onSubmit: async (taskId, bestWaId, worstWaId) => {
      action("onSubmit")(taskId, bestWaId, worstWaId);
      return true;
    },
  },
};

export default meta;

type Story = StoryObj<typeof BWSTaskMessage>;

export const FirstTask: Story = {};

export const LaterTask: Story = {
  args: {
    taskId: "task-4",
    taskNumber: 4,
  },
};

export const FirstTaskWithTwoOptions: Story = {
  args: {
    alternatives: fiveAlternatives.slice(0, 2),
  },
};

export const SubmissionFails: Story = {
  args: {
    onSubmit: async (taskId, bestWaId, worstWaId) => {
      action("onSubmit (fails)")(taskId, bestWaId, worstWaId);
      return false;
    },
  },
};
