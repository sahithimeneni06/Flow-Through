import { useState, useRef } from 'react';
import { Upload, X, Sparkles, Film } from 'lucide-react';



interface ReferenceUploadProps {
  onUploadSuccess: (referenceId: string, filename: string) => void;
}

export function ReferenceUpload({ onUploadSuccess }: ReferenceUploadProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleFile = async (file: File) => {
    if (!file.type.startsWith('video/')) {
      setError('Please upload a valid video file.');
      return;
    }

    setIsUploading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const url = import.meta.env.VITE_BACKEND_URL || 'http://localhost:5000';
      const response = await fetch(`${url}/api/upload/reference`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error('Upload failed');
      }

      const data = await response.json();
      if (data.success) {
        onUploadSuccess(data.reference_id, data.filename || file.name);
      } else {
        throw new Error(data.error || 'Upload failed');
      }
    } catch (err: any) {
      setError(err.message || 'An error occurred during upload.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFile(e.target.files[0]);
    }
  };

  return (
    <div className="flex flex-col items-center justify-center min-h-[70vh] px-4 py-12">
      {/* Title & Tagline */}
      <div className="text-center mb-10 max-w-3xl">
        <div className="inline-flex items-center space-x-2 px-3.5 py-1.5 rounded-full bg-purple-500/10 border border-purple-500/20 text-purple-300 text-xs font-extrabold uppercase tracking-widest mb-6 shadow-sm">
          <Sparkles size={14} className="text-purple-400" />
          <span>AI Continuity Assistant</span>
        </div>

        <h1 className="text-4xl md:text-6xl font-black tracking-tight text-white mb-6 leading-tight">
          Perfect Every Take. <br className="hidden sm:inline" />
          <span className="bg-gradient-to-r from-purple-400 via-violet-300 to-cyan-400 bg-clip-text text-transparent">
            Seamless Visual Alignment.
          </span>
        </h1>

        <p className="text-base md:text-lg text-gray-300 max-w-xl mx-auto leading-relaxed">
          Upload your reference video to generate a precision last-frame ghost overlay & real-time pose guidance.
        </p>
      </div>

      {/* Upload Zone */}
      <div 
        className={`glass-panel w-full max-w-xl p-8 sm:p-12 transition-all duration-300 border-2 border-dashed relative overflow-hidden group
          ${isDragging 
            ? 'border-purple-500 bg-purple-500/10 scale-[1.02] shadow-2xl shadow-purple-950/50' 
            : 'border-white/10 hover:border-purple-500/40 hover:bg-white/[0.02]'
          }`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
      >
        <div className="flex flex-col items-center text-center relative z-10">
          <div className="w-20 h-20 rounded-3xl bg-gradient-to-tr from-purple-600/30 to-indigo-600/30 border border-purple-500/30 flex items-center justify-center mb-6 shadow-xl group-hover:scale-105 transition-transform duration-300">
            <Film size={36} className="text-purple-300" />
          </div>
          
          <h3 className="text-xl font-bold text-white mb-2">Upload Reference Video</h3>
          <p className="text-sm text-gray-400 mb-8 max-w-sm">
            Drag & drop your reference clip here, or click to select from your device.
          </p>

          <input 
            type="file" 
            ref={fileInputRef} 
            onChange={handleChange} 
            accept="video/*" 
            className="hidden" 
          />

          <button 
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
            className="btn-primary px-8 py-3 text-base shadow-lg shadow-purple-950/50 min-h-[48px]"
          >
            {isUploading ? (
              <span className="flex items-center space-x-3">
                <span className="w-5 h-5 border-2 border-white/20 border-t-white rounded-full animate-spin"></span>
                <span>✦ ANALYZING REFERENCE...</span>
              </span>
            ) : (
              <span className="flex items-center space-x-2">
                <Upload size={18} />
                <span>Select Reference Video</span>
              </span>
            )}
          </button>
          
          {error && (
            <div className="mt-6 flex items-center text-rose-400 text-xs font-semibold bg-rose-500/10 border border-rose-500/20 px-4 py-2.5 rounded-xl shadow-sm">
              <X size={16} className="mr-2 flex-shrink-0" />
              <span>{error}</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
