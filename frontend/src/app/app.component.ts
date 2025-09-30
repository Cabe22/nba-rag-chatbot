import { Component } from '@angular/core';
import { ChatService } from './services/chat.service';

interface Message {
  sender: 'user' | 'bot';
  text: string;
  timestamp: Date;
  evidence?: any[];
}

@Component({
  selector: 'app-root',
  templateUrl: './app.component.html',
  styleUrls: ['./app.component.scss']
})
export class AppComponent {
  title = 'OKC AI Engineer - NBA Stats Assistant';
  messages: Message[] = [];
  userInput = '';
  isLoading = false;

  // Sample questions for user guidance
  sampleQuestions = [
    "Which team scored the most points in a single game?",
    "What was the highest scoring game?",
    "Which player had the most points in a game?",
    "Show me games where the home team won by more than 20 points"
  ];

  constructor(private chatService: ChatService) {
    // Welcome message
    this.messages.push({
      sender: 'bot',
      text: 'Welcome! Ask me about NBA statistics from the 2023-24 and 2024-25 seasons.',
      timestamp: new Date()
    });
  }

  sendMessage(): void {
    const input = this.userInput.trim();
    if (!input || this.isLoading) {
      return;
    }

    // User message
    this.messages.push({ 
      sender: 'user', 
      text: input,
      timestamp: new Date()
    });
       
    this.userInput = '';
    this.isLoading = true;

    // Call backend
    this.chatService.sendMessage(input).subscribe({
      next: (res: any) => {
        const reply = res?.answer || 'I couldn\'t find information about that.';
        this.messages.push({ 
          sender: 'bot', 
          text: reply,
          timestamp: new Date(),
          evidence: res?.evidence
        });
        this.isLoading = false;
        this.scrollToBottom();
      },
      error: (err) => {
        console.error('Error:', err);
        this.messages.push({ 
          sender: 'bot', 
          text: 'Sorry, I encountered an error. Please try again.',
          timestamp: new Date()
        });
        this.isLoading = false;
      }
    });
  }

  askSampleQuestion(question: string): void {
    this.userInput = question;
    this.sendMessage();
  }

  private scrollToBottom(): void {
    setTimeout(() => {
      const element = document.querySelector('.messages');
      if (element) {
        element.scrollTop = element.scrollHeight;
      }
    }, 100);
  }

  clearChat(): void {
    this.messages = [{
      sender: 'bot',
      text: 'Chat cleared. How can I help you with NBA statistics?',
      timestamp: new Date()
    }];
  }
}