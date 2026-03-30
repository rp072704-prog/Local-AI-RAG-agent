import { create } from 'zustand';

export interface Project {
  id: number;
  name: string;
  path: string;
  created_at: string;
  last_indexed_at?: string;
}

export interface Session {
  id: number;
  project_id: number;
  title: string;
  created_at: string;
}

export interface Message {
  id: number;
  session_id: number;
  role: 'user' | 'assistant';
  content: string;
  metadata_json?: string;
  created_at: string;
}

interface AppState {
  projects: Project[];
  sessions: Session[];
  messages: Message[];
  activeProjectId: number | null;
  activeSessionId: number | null;
  loading: boolean;
  
  setProjects: (projects: Project[]) => void;
  setSessions: (sessions: Session[]) => void;
  setMessages: (messages: Message[]) => void;
  setActiveProject: (id: number | null) => void;
  setActiveSession: (id: number | null) => void;
  setLoading: (loading: boolean) => void;
}

export const useStore = create<AppState>((set) => ({
  projects: [],
  sessions: [],
  messages: [],
  activeProjectId: null,
  activeSessionId: null,
  loading: false,

  setProjects: (projects) => set({ projects }),
  setSessions: (sessions) => set({ sessions }),
  setMessages: (messages) => set({ messages }),
  setActiveProject: (id) => set({ activeProjectId: id, activeSessionId: null, sessions: [], messages: [] }),
  setActiveSession: (id) => set({ activeSessionId: id, messages: [] }),
  setLoading: (loading) => set({ loading }),
}));
