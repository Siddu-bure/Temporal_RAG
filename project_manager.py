"""
Project Manager for Multi-Graph Support
Handles creation, loading, and management of multiple graph projects
"""

import json
from pathlib import Path
from datetime import datetime
import shutil

class ProjectManager:
    """Manages multiple graph projects"""
    
    def __init__(self, base_dir="work_dir"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        self.metadata_file = self.base_dir / "projects.json"
    
    def list_projects(self):
        """List all available projects"""
        if not self.metadata_file.exists():
            return {}
        
        try:
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        except:
            return {}
    
    def get_project_dir(self, project_id):
        """Get directory path for a project"""
        return self.base_dir / f"project_{project_id}"
    
    def create_project(self, project_id, name, description=""):
        """Create a new project"""
        projects = self.list_projects()
        
        if project_id in projects:
            raise ValueError(f"Project '{project_id}' already exists")
        
        # Create project directory
        project_dir = self.get_project_dir(project_id)
        project_dir.mkdir(exist_ok=True)
        
        # Add to metadata
        projects[project_id] = {
            "name": name,
            "description": description,
            "created": datetime.now().isoformat(),
            "last_used": datetime.now().isoformat(),
            "documents": 0,
            "events": 0,
            "entities": 0
        }
        
        self._save_metadata(projects)
        return project_dir
    
    def get_project_info(self, project_id):
        """Get information about a project"""
        projects = self.list_projects()
        return projects.get(project_id, None)
    
    def update_project_stats(self, project_id, docs=None, events=None, entities=None):
        """Update project statistics"""
        projects = self.list_projects()
        
        if project_id not in projects:
            return
        
        if docs is not None:
            projects[project_id]["documents"] = docs
        if events is not None:
            projects[project_id]["events"] = events
        if entities is not None:
            projects[project_id]["entities"] = entities
        
        projects[project_id]["last_used"] = datetime.now().isoformat()
        
        self._save_metadata(projects)
    
    def delete_project(self, project_id):
        """Delete a project and its data"""
        projects = self.list_projects()
        
        if project_id in projects:
            # Remove directory
            project_dir = self.get_project_dir(project_id)
            if project_dir.exists():
                shutil.rmtree(project_dir)
            
            # Remove from metadata
            del projects[project_id]
            self._save_metadata(projects)
    
    def project_exists(self, project_id):
        """Check if a project exists"""
        return project_id in self.list_projects()
    
    def get_project_graph_file(self, project_id):
        """Get the graph file path for a project"""
        return self.get_project_dir(project_id) / "graph_event_dynamic_graph.graphml"
    
    def _save_metadata(self, projects):
        """Save project metadata"""
        with open(self.metadata_file, 'w') as f:
            json.dump(projects, f, indent=2)

