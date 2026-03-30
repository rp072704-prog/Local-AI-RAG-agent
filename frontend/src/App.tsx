import React, { useEffect, useState } from 'react';
import { 
  MessageSquare, 
  Database, 
  Settings, 
  Plus, 
  Search, 
  Send, 
  Loader2, 
  LayoutDashboard,
  Box,
  ChevronRight,
  BookOpen,
  Info
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { useStore } from './store';
import axios from 'axios';

const API_BASE = 'http://localhost:8000/api';

const App: React.FC = () => {
  const { 
    projects, setProjects, 
    activeProjectId, setActiveProject,
    sessions, setSessions,
    activeSessionId, setActiveSession,
    messages, setMessages,
    loading, setLoading 
  } = useStore();

  const [activeTab, setActiveTab] = useState<'chat' | 'knowledge'>('chat');
  const [inputText, setInputText] = useState('');
  const [newProjectName, setNewProjectName] = useState('');
  const [newProjectPath, setNewProjectPath] = useState('');
  const [isCreatingProject, setIsCreatingProject] = useState(false);

  // --- Fetching Data ---

  useEffect(() => {
    fetchProjects();
  }, []);

  useEffect(() => {
    if (activeProjectId) {
      fetchSessions(activeProjectId);
    }
  }, [activeProjectId]);

  useEffect(() => {
    if (activeSessionId) {
      fetchMessages(activeSessionId);
    }
  }, [activeSessionId]);

  const fetchProjects = async () => {
    try {
      const res = await axios.get(`${API_BASE}/projects`);
      setProjects(res.data);
      if (res.data.length > 0 && !activeProjectId) {
        setActiveProject(res.data[0].id);
      }
    } catch (err) {
      console.error("Failed to fetch projects", err);
    }
  };

  const fetchSessions = async (projectId: number) => {
    try {
      const res = await axios.get(`${API_BASE}/projects/${projectId}/sessions`);
      setSessions(res.data);
      if (res.data.length > 0) {
        setActiveSession(res.data[res.data.length - 1].id);
      } else {
        createSession(projectId);
      }
    } catch (err) {
      console.error("Failed to fetch sessions", err);
    }
  };

  const fetchMessages = async (sessionId: number) => {
    try {
      const res = await axios.get(`${API_BASE}/sessions/${sessionId}/messages`);
      setMessages(res.data);
    } catch (err) {
      console.error("Failed to fetch messages", err);
    }
  };

  const createSession = async (projectId: number) => {
    try {
      const res = await axios.post(`${API_BASE}/sessions`, { project_id: projectId });
      setSessions([...sessions, res.data]);
      setActiveSession(res.data.id);
    } catch (err) {
      console.error("Failed to create session", err);
    }
  };

  const handleSendMessage = async () => {
    if (!inputText.trim() || !activeSessionId) return;
    
    const question = inputText;
    setInputText('');
    setLoading(true);

    try {
      // Optimistically add user message
      const optimUserMsg: any = { id: Date.now(), role: 'user', content: question, created_at: new Date().toISOString() };
      setMessages([...messages, optimUserMsg]);

      await axios.post(`${API_BASE}/sessions/${activeSessionId}/ask`, { question });
      
      // Refresh messages from server to get metadata and correct IDs
      fetchMessages(activeSessionId);
    } catch (err) {
      console.error("Failed to send message", err);
    } finally {
      setLoading(false);
    }
  };

  const handleCreateProject = async () => {
    if (!newProjectName.trim() || !newProjectPath.trim()) return;
    try {
      const res = await axios.post(`${API_BASE}/projects`, { name: newProjectName, path: newProjectPath });
      setProjects([...projects, res.data]);
      setActiveProject(res.data.id);
      setIsCreatingProject(false);
      setNewProjectName('');
      setNewProjectPath('');
    } catch (err) {
      console.error("Failed to create project", err);
    }
  };

  const handleIndexProject = async (id: number) => {
    setLoading(true);
    try {
      await axios.post(`${API_BASE}/projects/${id}/index`);
      fetchProjects(); // Refresh to update last_indexed_at
    } catch (err) {
      console.error("Failed to index project", err);
    } finally {
      setLoading(false);
    }
  };

  // --- Renderers ---

  return (
    <div className="flex h-screen bg-[#020617] text-slate-200 overflow-hidden">
      {/* Sidebar */}
      <aside className="w-80 glass-panel border-r border-white/5 flex flex-col z-10">
        <div className="p-6">
          <div className="flex items-center gap-3 mb-8">
            <div className="w-10 h-10 rounded-xl bg-teal-500/20 flex items-center justify-center text-teal-400 border border-teal-500/30">
              <Box size={24} />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-white">Local RAG</h1>
              <span className="text-xs font-medium text-teal-500 uppercase tracking-widest">Enterprise Suite</span>
            </div>
          </div>

          <button 
            onClick={() => setIsCreatingProject(!isCreatingProject)}
            className="w-full py-3 px-4 rounded-xl flex items-center justify-between bg-white/[0.05] hover:bg-white/[0.08] border border-white/10 transition-all text-sm font-medium"
          >
            <div className="flex items-center gap-2">
              <Plus size={18} className="text-teal-400" />
              <span>Create Workspace</span>
            </div>
            <ChevronRight size={14} className="text-slate-500" />
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-4 pb-4 space-y-1">
          <div className="text-[10px] font-bold text-slate-500 uppercase tracking-widest px-4 mb-2">Workspaces</div>
          {projects.map(p => (
            <motion.div 
              key={p.id}
              whileHover={{ x: 4 }}
              onClick={() => setActiveProject(p.id)}
              className={`p-4 rounded-2xl cursor-pointer transition-all border ${activeProjectId === p.id ? 'bg-teal-500/10 border-teal-500/30 shadow-lg shadow-teal-500/5' : 'bg-transparent border-transparent hover:bg-white/[0.05]'}`}
            >
              <div className="flex items-start justify-between">
                <div className="flex items-center gap-3">
                  <div className={`w-8 h-8 rounded-lg flex items-center justify-center ${activeProjectId === p.id ? 'bg-teal-500 text-white' : 'bg-slate-800 text-slate-400'}`}>
                    <Database size={16} />
                  </div>
                  <div>
                    <div className="text-sm font-semibold truncate max-w-[120px]">{p.name}</div>
                    <div className="text-[10px] text-slate-500 font-medium truncate max-w-[120px] opacity-60">{p.path}</div>
                  </div>
                </div>
              </div>
            </motion.div>
          ))}

          {activeProjectId && (
            <>
              <div className="text-[10px] font-bold text-slate-500 uppercase tracking-widest px-4 mt-6 mb-2">History</div>
              {sessions.map(s => (
                <div 
                  key={s.id}
                  onClick={() => setActiveSession(s.id)}
                  className={`p-3 rounded-xl cursor-pointer transition-all flex items-center gap-3 text-sm ${activeSessionId === s.id ? 'text-teal-400 bg-white/[0.03]' : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.02]'}`}
                >
                  <MessageSquare size={16} className={activeSessionId === s.id ? 'opacity-100' : 'opacity-40'} />
                  <span className="truncate">{s.title}</span>
                </div>
              ))}
              <button 
                onClick={() => createSession(activeProjectId)}
                className="w-full p-3 rounded-xl flex items-center gap-3 text-sm text-slate-500 hover:text-slate-300 transition-all border border-dashed border-white/5 hover:border-white/10 mt-2"
              >
                <Plus size={16} />
                <span>New Session</span>
              </button>
            </>
          )}
        </nav>

        <div className="p-4 border-t border-white/5 bg-black/20">
          <div className="flex items-center justify-around">
            <button 
              onClick={() => setActiveTab('chat')}
              className={`flex flex-col items-center gap-1.5 transition-all ${activeTab === 'chat' ? 'text-teal-400' : 'text-slate-500 hover:text-slate-400'}`}
            >
              <MessageSquare size={20} />
              <span className="text-[10px] font-bold uppercase tracking-tighter">Chat</span>
            </button>
            <button 
              onClick={() => setActiveTab('knowledge')}
              className={`flex flex-col items-center gap-1.5 transition-all ${activeTab === 'knowledge' ? 'text-teal-400' : 'text-slate-500 hover:text-slate-400'}`}
            >
              <BookOpen size={20} />
              <span className="text-[10px] font-bold uppercase tracking-tighter">Data</span>
            </button>
            <button className="flex flex-col items-center gap-1.5 text-slate-500 hover:text-slate-400 transition-all">
              <Settings size={20} />
              <span className="text-[10px] font-bold uppercase tracking-tighter">Config</span>
            </button>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex-1 flex flex-col relative overflow-hidden">
        {/* Header */}
        <header className="h-16 px-8 flex items-center justify-between glass-panel border-b border-white/5 z-10 shrink-0">
          <div className="flex items-center gap-3">
            <LayoutDashboard size={18} className="text-teal-500" />
            <span className="text-sm font-semibold text-slate-300">
              {activeTab === 'chat' ? 'Generative Workspace' : 'Knowledge Repository'}
              {activeProjectId && <span className="mx-2 text-slate-600">/</span>}
              {activeProjectId && <span className="text-white">{projects.find(p => p.id === activeProjectId)?.name}</span>}
            </span>
          </div>
          
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-white/[0.05] border border-white/10 text-[10px] font-bold uppercase tracking-wider text-slate-400">
              <div className="w-1.5 h-1.5 rounded-full bg-green-500 animate-pulse" />
              Agent Ready
            </div>
            <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-teal-500 to-emerald-400 border border-white/20 shadow-lg shadow-teal-500/20" />
          </div>
        </header>

        {/* Content */}
        <div className="flex-1 overflow-y-auto p-8 flex flex-col">
          <AnimatePresence mode="wait">
            {activeTab === 'chat' ? (
              <motion.div 
                key="chat"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -10 }}
                className="flex-1 flex flex-col gap-6 max-w-4xl mx-auto w-full pb-32"
              >
                {messages.length === 0 ? (
                  <div className="flex-1 flex flex-col items-center justify-center text-center">
                    <div className="w-20 h-20 rounded-3xl bg-teal-500/10 flex items-center justify-center text-teal-500 border border-teal-500/20 mb-6 shadow-2xl shadow-teal-500/5">
                      <MessageSquare size={40} />
                    </div>
                    <h2 className="text-2xl font-bold text-white mb-2 leading-tight">Your Local AI Assistant</h2>
                    <p className="text-slate-400 max-w-md mx-auto leading-relaxed">
                      Ask questions about your indexed documents. All processing happens locally for maximum privacy and low latency.
                    </p>
                  </div>
                ) : (
                  messages.map(m => (
                    <div key={m.id} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                      <div className={`max-w-[85%] rounded-3xl p-5 ${m.role === 'user' ? 'bg-teal-600 text-white shadow-xl shadow-teal-900/10' : 'glass-card text-slate-200'}`}>
                        <div className="text-[10px] font-bold uppercase tracking-widest mb-2 opacity-50">
                          {m.role === 'user' ? 'YOU' : 'AGENT'}
                        </div>
                        <div className="text-sm leading-relaxed whitespace-pre-wrap">{m.content}</div>
                        {m.metadata_json && (
                          <div className="mt-4 pt-4 border-t border-white/10 grid gap-2">
                             <div className="flex items-center gap-1.5 text-[10px] font-bold text-teal-400 uppercase tracking-wider mb-1">
                               <Info size={12} />
                               Sources
                             </div>
                             {JSON.parse(m.metadata_json).map((hit: any, i: number) => (
                               <div key={i} className="text-[10px] bg-white/[0.05] p-2 rounded-lg border border-white/5 text-slate-400 overflow-hidden">
                                 <div className="font-bold text-slate-300 truncate mb-1">{hit.citation}</div>
                                 <div className="opacity-70 line-clamp-2">{hit.text}</div>
                               </div>
                             ))}
                          </div>
                        )}
                      </div>
                    </div>
                  ))
                )}
                {loading && (
                  <div className="flex justify-start">
                    <div className="glass-card rounded-3xl p-5 flex items-center gap-3">
                      <Loader2 size={16} className="animate-spin text-teal-400" />
                      <span className="text-sm font-medium text-slate-400">Processing vector space...</span>
                    </div>
                  </div>
                )}
              </motion.div>
            ) : (
              <motion.div 
                key="knowledge"
                initial={{ opacity: 0, scale: 0.98 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.98 }}
                className="max-w-4xl mx-auto w-full space-y-8"
              >
                <div className="flex items-center justify-between mb-2">
                  <div>
                    <h2 className="text-2xl font-bold text-white mb-1">Knowledge Repositories</h2>
                    <p className="text-sm text-slate-400">Manage the local directories indexed for your RAG workflows.</p>
                  </div>
                  <button 
                    onClick={() => setIsCreatingProject(true)}
                    className="px-4 py-2 rounded-xl bg-teal-500 text-white text-sm font-bold flex items-center gap-2 shadow-lg shadow-teal-900/40 border border-teal-400"
                  >
                    <Plus size={18} />
                    New Workspace
                  </button>
                </div>

                <div className="grid gap-4">
                  {projects.map(p => (
                    <div key={p.id} className="glass-panel p-6 rounded-3xl flex items-center justify-between hover:border-white/20 transition-all group">
                      <div className="flex items-center gap-5">
                         <div className="w-14 h-14 rounded-2xl bg-white/[0.05] border border-white/10 flex items-center justify-center text-slate-400 group-hover:text-teal-400 transition-colors">
                            <Database size={28} />
                         </div>
                         <div>
                            <div className="text-lg font-bold text-white leading-tight">{p.name}</div>
                            <div className="text-sm text-slate-500 font-medium mb-2 truncate max-w-md">{p.path}</div>
                            <div className="flex gap-4">
                               <div className="flex items-center gap-1.5 text-[10px] font-bold text-slate-400 uppercase tracking-wider">
                                  <div className={`w-1.5 h-1.5 rounded-full ${p.last_indexed_at ? 'bg-teal-500' : 'bg-amber-500'}`} />
                                  {p.last_indexed_at ? `Last Indexed ${new Date(p.last_indexed_at).toLocaleDateString()}` : 'Not Indexed'}
                               </div>
                            </div>
                         </div>
                      </div>
                      <div className="flex gap-3">
                         <button 
                           onClick={() => handleIndexProject(p.id)}
                           disabled={loading}
                           className="px-5 py-2.5 rounded-xl bg-white/[0.05] hover:bg-white/[0.1] border border-white/10 text-xs font-bold transition-all disabled:opacity-50"
                         >
                           {loading ? 'indexing...' : 'Re-index'}
                         </button>
                         <button 
                           onClick={() => setActiveProject(p.id)}
                           className="px-5 py-2.5 rounded-xl bg-teal-500 hover:bg-teal-400 text-white text-xs font-bold shadow-lg shadow-teal-900/20 border border-teal-400"
                         >
                           Open
                         </button>
                      </div>
                    </div>
                  ))}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Input Area */}
        {activeTab === 'chat' && (
          <div className="absolute bottom-0 inset-x-0 p-8 pt-0 z-20 pointer-events-none">
            <div className="max-w-4xl mx-auto pointer-events-auto">
              <div className="glass-panel p-4 rounded-[32px] shadow-2xl relative border-white/10">
                <div className="flex items-center gap-4">
                  <div className="flex-1 relative">
                    <Search className="absolute left-4 top-1/2 -translate-y-1/2 text-slate-600" size={18} />
                    <input 
                      className="w-full bg-white/[0.04] border border-white/5 rounded-2xl py-4 pl-12 pr-4 text-sm focus:outline-none focus:border-teal-500/50 transition-all placeholder-slate-600"
                      placeholder="Ask anything about your documents..."
                      value={inputText}
                      onChange={(e) => setInputText(e.target.value)}
                      onKeyDown={(e) => e.key === 'Enter' && !e.shiftKey && handleSendMessage()}
                    />
                  </div>
                  <button 
                    onClick={handleSendMessage}
                    disabled={!inputText.trim() || loading}
                    className="w-14 h-14 rounded-2xl bg-teal-500 text-white flex items-center justify-center shadow-lg shadow-teal-900/40 hover:bg-teal-400 transition-all border border-teal-400 disabled:opacity-20 disabled:grayscale"
                  >
                    <Send size={20} />
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Modal: Create Project */}
        {isCreatingProject && (
          <div className="fixed inset-0 bg-black/80 backdrop-blur-md z-[100] flex items-center justify-center p-6">
            <motion.div 
              initial={{ opacity: 0, scale: 0.95 }}
              animate={{ opacity: 1, scale: 1 }}
              className="w-full max-w-md glass-panel p-8 rounded-[40px] border border-white/20 shadow-2xl"
            >
              <h3 className="text-2xl font-bold text-white mb-6">Create New Workspace</h3>
              <div className="space-y-5">
                <div className="space-y-2">
                  <label className="text-[10px] font-bold text-slate-500 uppercase tracking-widest pl-2">Workspace Name</label>
                  <input 
                    className="w-full bg-white/[0.05] border border-white/10 rounded-2xl py-4 px-5 text-sm focus:outline-none focus:border-teal-500 transition-all"
                    placeholder="e.g. Legal Research"
                    value={newProjectName}
                    onChange={(e) => setNewProjectName(e.target.value)}
                  />
                </div>
                <div className="space-y-2">
                  <label className="text-[10px] font-bold text-slate-500 uppercase tracking-widest pl-2">Local Folder Path</label>
                  <input 
                    className="w-full bg-white/[0.05] border border-white/10 rounded-2xl py-4 px-5 text-sm focus:outline-none focus:border-teal-500 transition-all"
                    placeholder="e.g. C:\Users\Documents"
                    value={newProjectPath}
                    onChange={(e) => setNewProjectPath(e.target.value)}
                  />
                </div>
                <div className="flex gap-4 pt-6">
                  <button 
                    onClick={() => setIsCreatingProject(false)}
                    className="flex-1 py-4 rounded-2xl bg-white/[0.05] hover:bg-white/[0.1] text-sm font-bold border border-white/10 transition-all"
                  >
                    Cancel
                  </button>
                  <button 
                    onClick={handleCreateProject}
                    className="flex-3 py-4 rounded-2xl bg-teal-500 text-white text-sm font-bold shadow-xl shadow-teal-900/40 border border-teal-400 transition-all"
                  >
                    Create workspace
                  </button>
                </div>
              </div>
            </motion.div>
          </div>
        )}
      </main>
    </div>
  );
};

export default App;
